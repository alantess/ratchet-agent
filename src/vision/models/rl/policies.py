from collections.abc import Callable
from typing import NamedTuple, Self

import torch

from vision.models.gbdt import DiscreteSurvivalGBT
from vision.models.rl.config import Config, EpisodeConfig
from vision.models.rl.env import FeeBumpEnv, blocks_left_column
from vision.models.rl.forest import Forest, forest_from_booster
from vision.models.rl.tape import Tape

type Policy = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
"""Maps observations and legal actions to one action per env."""


class Result(NamedTuple):
    """Outcome of one episode per env."""

    saved: torch.Tensor  # reward: share saved against the baseline fee
    paid: torch.Tensor  # sat/vB; 0 on a miss
    missed: torch.Tensor
    bumps: torch.Tensor
    blocks: torch.Tensor  # waited until it was mined or missed
    beaten: torch.Tensor  # share of its block that paid less; 0 on a miss
    start: torch.Tensor  # seconds since the first tick
    deadline: torch.Tensor  # blocks allowed
    actions: torch.Tensor  # [blocks left, action] how often each was chosen

    def average_paid(self) -> float:
        """Return the average fee rate of the transactions that were mined."""
        return (self.paid.sum() / (~self.missed).sum().clamp(min=1)).item()


def evaluate(env: FeeBumpEnv, policy: Policy) -> Result:
    """Play episode 0 of every env and return how each one went."""
    obs, legal = env.reset()
    start, deadline = env.state.time, env.state.blocks_left
    longest = max(env.config.episode.deadlines)
    actions = torch.zeros(longest + 1, env.n_actions, device=env.device)
    running = torch.ones(env.n_envs, dtype=torch.bool, device=env.device)
    reward = torch.zeros(env.n_envs, device=env.device)
    beaten = torch.zeros_like(reward)
    paid = torch.zeros_like(reward)
    bumps = torch.zeros_like(reward)
    blocks = torch.zeros_like(reward)
    missed = torch.zeros_like(running)
    while running.any():
        action = policy(obs, legal)
        chosen = (env.state.blocks_left, action)
        actions.index_put_(chosen, running.float(), accumulate=True)
        step = env.step(action)
        obs, legal = step.obs, step.legal
        reward += step.reward * running
        bumps += step.info.bumped & running
        blocks += step.info.block & running
        beaten += step.info.beaten * (step.info.mined & running)
        paid += step.info.rate * (step.info.mined & running)
        missed |= step.done & ~step.info.mined & running
        running &= ~step.done
    return Result(reward, paid, missed, bumps, blocks, beaten, start, deadline, actions)


def calibrate(env: FeeBumpEnv, groups: int = 10) -> torch.Tensor:
    """Compare the GBDT's chances for random bids with what the next block mined.

    Returns [groups, 3]: per range of chances the tests, sum of chances and number mined.
    """
    obs, legal = env.reset()
    generator = torch.Generator(env.device).manual_seed(0)
    action = torch.multinomial(legal.float(), 1, generator=generator)
    chance = obs[:, -env.n_actions :].gather(1, action).squeeze(1)
    action = action.squeeze(1)
    waiting = torch.ones_like(action, dtype=torch.bool)
    mined = torch.zeros_like(waiting)
    while waiting.any():
        info = env.step(action).info
        mined |= info.mined & waiting
        waiting &= ~info.block
        action = torch.zeros_like(action)  # hold until the block comes
    group = (chance * groups).long().clamp(max=groups - 1)
    rows = torch.stack([torch.ones_like(chance), chance, mined.float()], dim=1)
    return torch.zeros(groups, 3, device=env.device).index_add_(0, group, rows)


def fit_forecast(config: Config, tape: Tape, device: torch.device) -> Forest:
    """Fit the GBDT to how long simulated transactions wait when never bumped."""
    env = FeeBumpEnv(
        config.env,
        tape,
        None,
        device,
        seed=config.seed + 1,
        n_envs=config.gbdt.episodes,
        compile=False,
    )
    obs, _ = env.reset()
    hold = torch.zeros(env.n_envs, dtype=torch.long, device=device)
    running = torch.ones_like(hold, dtype=torch.bool)
    mined = torch.zeros_like(running)
    waited = torch.zeros_like(hold)
    while running.any():
        step = env.step(hold)
        waited += step.info.block & running
        mined |= step.info.mined & running
        running &= ~step.done

    model = DiscreteSurvivalGBT(
        n_trees=config.gbdt.n_trees,
        lr=config.gbdt.learning_rate,
        max_depth=config.gbdt.max_depth,
    )
    model.fit(obs[:, 1:-1], waited, mined)  # not the baseline and blocks left
    return forest_from_booster(model.booster, config.gbdt.max_depth, device)


def never_bump(obs: torch.Tensor, legal: torch.Tensor) -> torch.Tensor:
    """Keep the starting fee."""
    return torch.zeros(len(obs), dtype=torch.long, device=obs.device)


class Schedule:
    """Bid one fixed price depth for each number of blocks left."""

    def __init__(self, episode: EpisodeConfig, actions: torch.Tensor) -> None:
        self.longest = max(episode.deadlines)
        self.left = blocks_left_column(episode)
        self.actions = actions  # [longest + 1]

    @classmethod
    def tune(cls, env: FeeBumpEnv) -> Self:
        """Find the depths that save most in this env."""
        episode = env.config.episode
        actions = torch.zeros(max(episode.deadlines) + 1, dtype=torch.long)
        schedule = cls(episode, actions.to(env.device))
        # Work backwards, so later bids are already tuned when choosing earlier ones
        for blocks_left in range(1, schedule.longest + 1):
            saved = []
            for action in range(env.n_actions):
                schedule.actions[blocks_left] = action
                saved.append(evaluate(env, schedule).saved.mean())
            schedule.actions[blocks_left] = torch.stack(saved).argmax()
        return schedule

    def __call__(self, obs: torch.Tensor, legal: torch.Tensor) -> torch.Tensor:
        left = (obs[:, self.left] * self.longest).round().long()
        action = self.actions[left]
        allowed = legal.gather(1, action[:, None]).squeeze(1)
        return torch.where(allowed, action, 0)


class ForecastPolicy:
    """Follow the GBDT: weigh each bid's price against its chance of being mined.

    Costs are multiples of the baseline fee, as in the reward. Failing to be mined costs the
    average future cost with one block less, worked out backwards from the deadline.
    """

    def __init__(self, episode: EpisodeConfig, future: torch.Tensor) -> None:
        self.longest = max(episode.deadlines)
        self.depths = len(episode.depths_mvb)
        self.reference = episode.depths_mvb.index(episode.reference_depth_mvb)
        self.miss_factor = episode.miss_factor
        self.unit = episode.depths_mvb.index(episode.baseline_depth_mvb)
        self.left = blocks_left_column(episode)
        self.future = future  # [longest + 1] average cost by blocks left

    @classmethod
    def tune(cls, env: FeeBumpEnv) -> Self:
        """Work out the average future costs in this env."""
        episode = env.config.episode
        future = torch.full((max(episode.deadlines) + 1,), episode.miss_factor)
        policy = cls(episode, future.to(env.device))
        obs, legal = env.reset()
        for blocks_left in range(1, policy.longest + 1):
            left = torch.full((len(obs),), blocks_left, device=env.device)
            cost = policy._cost(obs, legal, left).amin(dim=1)
            policy.future[blocks_left] = cost.mean()
        return policy

    def _cost(
        self, obs: torch.Tensor, legal: torch.Tensor, left: torch.Tensor
    ) -> torch.Tensor:
        """Return the expected cost of each action."""
        ratios = obs[:, 1 : self.depths].exp()
        before, after = ratios[:, : self.reference], ratios[:, self.reference :]
        ratios = torch.cat([before, torch.ones_like(ratios[:, :1]), after], dim=1)
        own = obs[:, self.depths].exp()
        rates = torch.cat([own[:, None], ratios], dim=1)
        baseline = obs[:, 0].exp()
        limit = self.miss_factor * torch.maximum(ratios[:, self.unit], baseline)
        rates[:, 1:] = torch.minimum(rates[:, 1:], limit[:, None])
        rates = rates / baseline[:, None]
        chance = obs[:, -rates.shape[1] :]
        later = torch.maximum(self.future[left - 1][:, None], rates)
        cost = chance * rates + (1 - chance) * later
        return cost.masked_fill(~legal, torch.inf)

    def __call__(self, obs: torch.Tensor, legal: torch.Tensor) -> torch.Tensor:
        left = (obs[:, self.left] * self.longest).round().long()
        return self._cost(obs, legal, left).argmin(dim=1)


def hindsight_costs(env: FeeBumpEnv) -> torch.Tensor:
    """Return [N, blocks] the lowest fee rate that gets into each coming block.

    Every recorded cutoff is known. A block past the deadline, or after the one that
    mines the starting rate, is infinite.
    """
    env.reset()
    state, rules, tape = env.state, env.rules, env.tape
    ahead = torch.arange(int(rules.deadlines.amax()), device=env.device)
    cutoffs = tape.block_cutoff[state.next_block[:, None] + ahead]
    cutoffs = cutoffs.masked_fill(ahead >= state.blocks_left[:, None], torch.inf)
    start = state.rate[:, None]
    cost = torch.where(
        cutoffs <= start,
        start,
        torch.maximum(cutoffs, start + rules.min_increment),
    )
    # Once the starting rate is enough, the transaction is mined and cannot wait
    mined = (cutoffs <= start).cumsum(dim=1) - (cutoffs <= start).long()
    return cost.masked_fill(mined > 0, torch.inf)


def hindsight(env: FeeBumpEnv) -> torch.Tensor:
    """Return the best possible reward per env, knowing every recorded cutoff."""
    costs = hindsight_costs(env)
    return 1 - costs.amin(dim=1) / env.state.baseline


def lost(
    result: Result, costs: torch.Tensor, baseline: torch.Tensor
) -> dict[str, float]:
    """Split the saving lost against perfect hindsight by cause.

    Args:
        result: Episodes played in the env that costs came from.
        costs: [N, blocks] from hindsight_costs.
        baseline: [N] baseline fee rate.

    Returns:
        Average share of the baseline lost by paying more than its block needed
        (overbid), by getting into a dearer block than the cheapest (timing), and by
        missing the deadline (missed).
    """
    best = costs.amin(dim=1)
    block = (result.blocks.long() - 1).clamp(min=0)
    needed = costs.gather(1, block[:, None]).squeeze(1)
    parts = {
        "overbid": (result.paid - needed) / baseline,
        "timing": (needed - best) / baseline,
        "missed": 1 - best / baseline - result.saved,
    }
    mined = {"overbid": True, "timing": True, "missed": False}
    return {
        cause: torch.where(result.missed != mined[cause], part, 0).mean().item()
        for cause, part in parts.items()
    }
