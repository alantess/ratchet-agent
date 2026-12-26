from typing import NamedTuple

import torch

from vision.models.rl.config import EnvConfig, EpisodeConfig
from vision.models.rl.forest import Forest
from vision.models.rl.tape import Tape

# SplitMix64 constants, as signed 64-bit integers
_GOLDEN = 0x9E3779B97F4A7C15 - 2**64
_MIX_1 = 0xBF58476D1CE4E5B9 - 2**64
_MIX_2 = 0x94D049BB133111EB - 2**64

# What each random number is used for
_START, _DEADLINE, _LOW_START, _LOW_RATE, _REAL_RATE, _BLOCK_GAP, _ROOM = range(1, 8)
_MAX_STEPS = 4096  # steps per episode before block gaps would repeat


class Rules(NamedTuple):
    """Numeric settings as tensors, so changing them never recompiles."""

    depths: torch.Tensor  # [D] vB
    deadlines: torch.Tensor  # [L] blocks
    mean_gap: torch.Tensor
    lag: torch.Tensor
    step: torch.Tensor
    low_share: torch.Tensor
    min_increment: torch.Tensor
    miss_factor: torch.Tensor


class Layout(NamedTuple):
    """Fixed numbers that the compiled code treats as constants."""

    reference: int  # index of the depth whose price the others are compared with
    baseline: int  # index of the depth that gets into the next block almost for sure
    tick_s: int


class State(NamedTuple):
    """One fake transaction per env and the mempool it waits in."""

    time: torch.Tensor  # [N] seconds since the first tick
    since_block: torch.Tensor  # [N] seconds since the last block
    mempool: torch.Tensor  # [N, B] real vB waiting per fee-rate bin
    rate: torch.Tensor  # [N] fee rate of the fake transaction
    baseline: torch.Tensor  # [N] usual next-block fee rate when the episode started
    blocks_left: torch.Tensor  # [N]
    next_block: torch.Tensor  # [N] used with recorded blocks only
    episode: torch.Tensor  # [N]
    steps: torch.Tensor  # [N]


class Info(NamedTuple):
    """What happened in a step, for display and metrics."""

    bumped: torch.Tensor
    block: torch.Tensor
    cutoff: torch.Tensor
    mined: torch.Tensor
    rate: (
        torch.Tensor
    )  # rate that counted, which is the old one if a bump came too late
    beaten: torch.Tensor  # share of the block's real vB that paid less


class Step(NamedTuple):
    """Result of a step. Where done, obs and legal belong to the next episode."""

    obs: torch.Tensor
    reward: torch.Tensor
    done: torch.Tensor
    legal: torch.Tensor
    info: Info


def _shift(z: torch.Tensor, bits: int) -> torch.Tensor:
    """Logical right shift, which int64 lacks."""
    return (z >> bits) & ((1 << (64 - bits)) - 1)


def _mix(z: torch.Tensor) -> torch.Tensor:
    z = (z ^ _shift(z, 30)) * _MIX_1
    z = (z ^ _shift(z, 27)) * _MIX_2
    return z ^ _shift(z, 31)


def uniform(key: torch.Tensor, counter: torch.Tensor, purpose: int) -> torch.Tensor:
    """Return numbers in [0, 1) that depend only on the inputs.

    torch.Generator does not work inside fully compiled code, and this also gives every
    policy the same episodes.
    """
    z = _mix(_mix(key + _GOLDEN * counter) + purpose)
    return _shift(z, 40).float() * 2.0**-24


def _prices(tape: Tape, depths: torch.Tensor, mempool: torch.Tensor) -> torch.Tensor:
    """Return the fee rate at each depth, counted from the best-paying transactions."""
    n, bins = mempool.shape
    filled = mempool.flip(1).cumsum(dim=1)
    depths = depths.expand(n, -1).contiguous()
    index = torch.searchsorted(filled, depths).clamp(max=bins - 1)
    return tape.edges[bins - index]


def _inflow(tape: Tape, tick_s: int, time: torch.Tensor, seconds: int) -> torch.Tensor:
    """Return the net vB that arrived per bin over the last seconds, without blocks."""
    now = (time // tick_s).clamp(max=tape.flow.shape[0] - 1)
    return tape.flow[now] - tape.flow[(now - seconds // tick_s).clamp(min=0)]


def _bin_width(tape: Tape) -> torch.Tensor:
    return (tape.edges[1] / tape.edges[0]).log()


def observe(
    tape: Tape,
    rules: Rules,
    forest: Forest | None,
    layout: Layout,
    state: State,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return observations, legal actions, and the fee rate each action leads to.

    Every fee rate is a log relative to the reference price, so the state looks the same
    whether the market is at 2 or 200 sat/vB. With D price depths:
        baseline, D - 1 other prices, own rate, real MvB ahead, MvB that arrived above
        the own rate over 5 and 15 min, how much the last 10 min of arrivals raised the
        prices 1 and 3 MvB deep, time since the last block, blocks left and, with a
        forest, the chance of being mined in the next block after each action.
    """
    n, bins = state.mempool.shape
    prices = _prices(tape, rules.depths, state.mempool)
    # A miss costs about this much, so bidding more is never worth it
    limit = torch.maximum(prices[:, layout.baseline], state.baseline)
    # The smallest raise allowed also gets past a price just above the own rate
    least = state.rate[:, None] + rules.min_increment
    bids = torch.where(prices > state.rate[:, None], prices.maximum(least), prices)
    bids = bids.minimum(rules.miss_factor * limit[:, None])
    legal = bids >= least
    rates = torch.where(legal, bids, state.rate[:, None])
    rates = torch.cat([state.rate[:, None], rates], dim=1)
    legal = torch.cat([torch.ones_like(legal[:, :1]), legal], dim=1)

    i = layout.reference
    price = prices[:, i : i + 1]
    others = torch.cat([prices[:, :i], prices[:, i + 1 :]], dim=1)
    baseline = (state.baseline[:, None] / price).log()
    others = (others / price).log()

    # Real vB paying more than each rate, and how much of it arrived lately
    # Bids sit exactly on bin edges, so search the edges: a logarithm rounds wrongly
    bin_ = torch.searchsorted(tape.edges, rates, right=True) - 1
    bin_ = bin_.clamp(0, bins - 1)

    def above(vb: torch.Tensor) -> torch.Tensor:
        from_top = vb.flip(1).cumsum(dim=1)
        return (from_top.gather(1, bins - 1 - bin_) - vb.gather(1, bin_)) / 1e6

    ahead = above(state.mempool).clamp(max=4) / 2
    recent = [above(_inflow(tape, layout.tick_s, state.time, s)) for s in (300, 900)]
    own = torch.stack([(rates / price).log(), ahead, *recent], dim=2)

    # Compare with the same mempool without the last 10 minutes of arrivals
    calm = (state.mempool - _inflow(tape, layout.tick_s, state.time, 600)).clamp(min=0)
    blocks_deep = rules.depths.new_tensor([1_000_000, 3_000_000])
    now, then = (_prices(tape, blocks_deep, m) for m in (state.mempool, calm))
    momentum = (now / then).log()

    since = (state.since_block[:, None] / 600).log1p()
    left = state.blocks_left[:, None] / rules.deadlines.amax()
    parts = [baseline, others, own[:, 0], momentum, since, left]
    if forest is not None:
        actions = rates.shape[1]
        shared = [
            part[:, None].expand(-1, actions, -1) for part in (others, momentum, since)
        ]
        first_block = torch.ones_like(own[:, :, :1])
        inputs = torch.cat([shared[0], own, *shared[1:], first_block], dim=2)
        margin = forest.margin(inputs.view(n * actions, -1))
        parts.append(torch.sigmoid(margin).view(n, actions))
    return torch.cat(parts, dim=1), legal, rates


def new_episode(
    tape: Tape,
    rules: Rules,
    key: torch.Tensor,
    episode: torch.Tensor,
    layout: Layout,
) -> State:
    """Insert a fake transaction at a random recorded moment."""
    which = (uniform(key, episode, _START) * tape.n_starts).long()
    tick = tape.starts[which]
    mempool = tape.mempool[tick]
    count = rules.deadlines.shape[0]
    deadline = rules.deadlines[(uniform(key, episode, _DEADLINE) * count).long()]

    # Start low (between the floor and the reference price), or copy a real sender
    floor = tape.edges[0]
    prices = _prices(tape, rules.depths, mempool)
    price = prices[:, layout.reference]
    low = floor * (price / floor) ** uniform(key, episode, _LOW_RATE)
    pool = tape.start_rates.shape[1]
    pick = (uniform(key, episode, _REAL_RATE) * pool).long()
    real = tape.start_rates[tick, pick]
    rate = torch.where(uniform(key, episode, _LOW_START) < rules.low_share, low, real)

    return State(
        time=tick * layout.tick_s,
        since_block=tick * layout.tick_s - tape.block_time[tape.next_block[tick] - 1],
        mempool=mempool,
        rate=torch.minimum(rate, tape.baseline[tick]),
        baseline=tape.baseline[tick],
        blocks_left=deadline,
        next_block=tape.next_block[tick],
        episode=episode.clone(),
        steps=torch.zeros_like(tick),
    )


def advance(
    tape: Tape,
    rules: Rules,
    key: torch.Tensor,
    state: State,
    new_rate: torch.Tensor,
    tick_s: int,
    recorded: bool,
) -> tuple[State, torch.Tensor, torch.Tensor, Info]:
    """Move to the next block or decision and return state, reward, done and info."""
    bins = state.mempool.shape[1]
    last_tick = tape.mempool.shape[0] - 1
    if recorded:
        gap = (tape.block_time[state.next_block] - state.time).clamp(min=0)
    else:
        counter = state.episode * _MAX_STEPS + state.steps
        wait = -torch.log1p(-uniform(key, counter, _BLOCK_GAP))
        gap = (rules.mean_gap * wait).ceil().long()
    block = gap <= rules.step
    time = state.time + torch.minimum(gap, rules.step)
    block_time = time

    if recorded:
        # The tape shows a block's effect from the first tick after it
        time = torch.where(block, (time + tick_s - 1) // tick_s * tick_s, time)
        mempool = tape.mempool[(time // tick_s).clamp(max=last_tick)]
        cutoff = tape.block_cutoff[state.next_block]
        block_state = state.mempool
    else:
        before = tape.flow[(state.time // tick_s).clamp(max=last_tick)]
        after = tape.flow[(time // tick_s).clamp(max=last_tick)]
        block_state = (state.mempool + after - before).clamp(min=0)
        # Take the best-paying transactions, as many as a random real block had room for
        which = (uniform(key, counter, _ROOM) * tape.n_rooms).long()
        room = tape.rooms[which][:, None]
        best = block_state.flip(1)
        filled = best.cumsum(dim=1)
        taken = torch.minimum((room - filled + best).clamp(min=0), best)
        last = (filled < room).sum(dim=1).clamp(max=bins - 1)
        share = taken.gather(1, last[:, None]) / best.gather(1, last[:, None]).clamp(1)
        cutoff = tape.edges[bins - last] * (-share[:, 0] * _bin_width(tape)).exp()
        mempool = torch.where(block[:, None], (best - taken).flip(1), block_state)

    # A bump just before a block comes too late, so the old rate counts
    rate = torch.where(gap >= rules.lag, new_rate, state.rate)
    mined = block & (rate >= cutoff)
    blocks_left = state.blocks_left - block.long()
    done = mined | (blocks_left <= 0)

    # The share saved against paying the baseline. A miss costs a multiple of the fee
    # that was needed, so it is worse than confirming however high fees go
    needed = torch.maximum(cutoff, state.baseline)
    cost = torch.where(mined, rate, rules.miss_factor * needed)
    reward = torch.where(done, 1 - cost / state.baseline, 0)

    # Rank among the real transactions in the same block
    paying = tape.edges[1:]
    included = torch.where(paying >= cutoff[:, None], block_state, 0)
    less = torch.where(paying <= rate[:, None], included, 0).sum(dim=1)
    beaten = less / included.sum(dim=1).clamp(min=1)

    info = Info(new_rate > state.rate, block, cutoff, mined, rate, beaten)
    following = State(
        time=time,
        since_block=torch.where(
            block, time - block_time, state.since_block + rules.step
        ),
        mempool=mempool,
        rate=new_rate,
        baseline=state.baseline,
        blocks_left=blocks_left,
        next_block=state.next_block + block.long(),
        episode=state.episode,
        steps=state.steps + 1,
    )
    return following, reward, done, info


def blocks_left_column(episode: EpisodeConfig) -> int:
    """Return where the observation holds the blocks left; the chances come after it."""
    return len(episode.depths_mvb) + 7


class FeeBumpEnv:
    """A batch of fake transactions waiting in a real mempool.

    Each episode inserts one fake transaction, which must be mined within a deadline.
    Action 0 holds; action i raises its fee to the price at the i-th depth, by at least
    min_increment (RBF). The reward is the share saved against the baseline, the usual
    fee rate for the next block when the episode started: 0.4 means 40% cheaper. A miss
    costs miss_factor times the fee rate that was needed, and waiting gives 0.

    Args:
        config: Env settings.
        tape: Recorded market for one split.
        forest: GBDT forecast to add to the state, or None.
        device: Where to run.
        seed: Same seed, same episodes, whatever the policy.
        recorded: Use the recorded blocks instead of random ones, for testing.
        n_envs: Number of envs; defaults to the config.
        compile: Compile the step with torch.compile.
    """

    def __init__(
        self,
        config: EnvConfig,
        tape: Tape,
        forest: Forest | None,
        device: torch.device,
        seed: int,
        recorded: bool = False,
        n_envs: int | None = None,
        compile: bool = True,
    ) -> None:
        self.config = config
        self.tape = tape
        self.forest = forest
        self.device = device
        self.recorded = recorded
        self.n_envs = n_envs or config.n_envs
        blocks, episode = config.blocks, config.episode
        self.n_actions = len(episode.depths_mvb) + 1
        self.obs_dim = blocks_left_column(episode) + 1
        if forest is not None:
            self.obs_dim += self.n_actions
        self._layout = Layout(
            episode.depths_mvb.index(episode.reference_depth_mvb),
            episode.depths_mvb.index(episode.baseline_depth_mvb),
            config.tape.tick_s,
        )

        def number(value: float) -> torch.Tensor:
            return torch.tensor(value, device=device)

        self.rules = Rules(
            depths=number([round(depth * 1e6) for depth in episode.depths_mvb]),
            deadlines=number(episode.deadlines),
            mean_gap=number(blocks.mean_gap_s),
            lag=number(blocks.lag_s),
            step=number(episode.step_s),
            low_share=number(episode.low_start_share),
            min_increment=number(episode.min_increment),
            miss_factor=number(episode.miss_factor),
        )
        self.seed(seed)
        self._step = torch.compile(self._pure_step, fullgraph=True, disable=not compile)

    def seed(self, seed: int, first_env: int = 0) -> None:
        """Choose which episodes come next; takes effect at the next reset.

        A smaller env can replay part of a larger one by starting at first_env.
        """
        envs = torch.arange(self.n_envs, device=self.device) + first_env
        self._key = _mix(_mix(envs) + seed)

    @torch.no_grad()
    def reset(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Start episode 0 in every env and return observations and legal actions."""
        episode = torch.zeros(self.n_envs, dtype=torch.long, device=self.device)
        self.state = self._new_episode(self.tape, self.rules, self._key, episode)
        obs, legal, _ = self.look()
        return obs, legal

    @torch.no_grad()
    def step(self, action: torch.Tensor) -> Step:
        """Apply one action per env; finished envs start their next episode."""
        self.state, step = self._step(
            self.tape, self.rules, self.forest, self._key, self.state, action
        )
        return step

    def look(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return the current observations, legal actions and fee rate per action."""
        return self._observe(self.tape, self.rules, self.forest, self.state)

    def prices(self) -> torch.Tensor:
        """Return the current fee rate at each depth."""
        return _prices(self.tape, self.rules.depths, self.state.mempool)

    def _observe(
        self, tape: Tape, rules: Rules, forest: Forest | None, state: State
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return observe(tape, rules, forest, self._layout, state)

    def _new_episode(
        self, tape: Tape, rules: Rules, key: torch.Tensor, episode: torch.Tensor
    ) -> State:
        return new_episode(tape, rules, key, episode, self._layout)

    def _pure_step(
        self,
        tape: Tape,
        rules: Rules,
        forest: Forest | None,
        key: torch.Tensor,
        state: State,
        action: torch.Tensor,
    ) -> tuple[State, Step]:
        _, _, rates = self._observe(tape, rules, None, state)
        new_rate = rates.gather(1, action[:, None]).squeeze(1)
        following, reward, done, info = advance(
            tape, rules, key, state, new_rate, self._layout.tick_s, self.recorded
        )
        fresh = self._new_episode(tape, rules, key, state.episode + 1)
        state = State(
            *(
                torch.where(done.view(-1, *[1] * (new.dim() - 1)), new, old)
                for new, old in zip(fresh, following)
            )
        )
        obs, legal, _ = self._observe(tape, rules, forest, state)
        return state, Step(obs, reward, done, legal, info)
