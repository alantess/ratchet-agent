from dataclasses import asdict
from itertools import pairwise
from pathlib import Path
from typing import NamedTuple, Self

import torch
from torch import nn
from torch.nn import functional as F

from vision.models.rl.config import ModelConfig


class Batch(NamedTuple):
    """Transitions; next_legal masks the actions allowed in next_obs."""

    obs: torch.Tensor
    action: torch.Tensor
    reward: torch.Tensor
    done: torch.Tensor
    next_obs: torch.Tensor
    next_legal: torch.Tensor


class ReplayBuffer:
    """Ring buffer on the device that stores one row per env and step."""

    def __init__(
        self, capacity: int, obs_dim: int, n_actions: int, device: torch.device
    ) -> None:
        self.capacity = capacity
        self.size = 0
        self.position = 0
        self.data = Batch(
            obs=torch.zeros(capacity, obs_dim, device=device),
            action=torch.zeros(capacity, dtype=torch.long, device=device),
            reward=torch.zeros(capacity, device=device),
            done=torch.zeros(capacity, dtype=torch.bool, device=device),
            next_obs=torch.zeros(capacity, obs_dim, device=device),
            next_legal=torch.zeros(
                capacity, n_actions, dtype=torch.bool, device=device
            ),
        )

    def add(self, batch: Batch) -> None:
        """Store a batch, overwriting the oldest rows once full."""
        n = len(batch.action)
        rows = torch.arange(self.position, self.position + n) % self.capacity
        rows = rows.to(batch.action.device)
        for stored, new in zip(self.data, batch):
            stored[rows] = new
        self.position = (self.position + n) % self.capacity
        self.size = min(self.size + n, self.capacity)

    def sample(self, n: int, generator: torch.Generator) -> Batch:
        """Draw n stored transitions with replacement."""
        device = self.data.action.device
        rows = torch.randint(self.size, (n,), device=device, generator=generator)
        return Batch(*(stored[rows] for stored in self.data))


def mlp(size_in: int, size_out: int, hidden: list[int]) -> nn.Sequential:
    """Build a fully connected network."""
    sizes = [size_in, *hidden]
    layers: list[nn.Module] = []
    for n_in, n_out in pairwise(sizes):
        layers += [nn.Linear(n_in, n_out), nn.LayerNorm(n_out), nn.SiLU()]
    return nn.Sequential(*layers, nn.Linear(sizes[-1], size_out))


class QRDQN:
    """Double DQN that predicts a range of outcomes per action, with illegal ones masked.

    For each action it learns quantiles of the total reward instead of only the average,
    so rare and costly misses are kept apart from ordinary results.

    Args:
        obs_dim: Observation size.
        n_actions: Number of discrete actions.
        config: Model settings.
        device: Where the networks and replay buffer live.
        seed: Seed for the initial weights, exploration and replay sampling.
        compile: Compile action selection and the loss with torch.compile.
    """

    def __init__(
        self,
        obs_dim: int,
        n_actions: int,
        config: ModelConfig,
        device: torch.device,
        seed: int,
        compile: bool = True,
    ) -> None:
        self.obs_dim = obs_dim
        self.n_actions = n_actions
        self.config = config
        self.env_steps = 0
        self.generator = torch.Generator(device).manual_seed(seed)
        with torch.random.fork_rng(devices=[]):  # weights are drawn on the CPU
            torch.manual_seed(seed)
            size = n_actions * config.quantiles
            self.online = mlp(obs_dim, size, config.hidden).to(device)
            self.target = mlp(obs_dim, size, config.hidden).to(device)
        self.target.load_state_dict(self.online.state_dict())
        self.target.requires_grad_(False)

        n = config.quantiles
        self._levels = (torch.arange(n, device=device) + 0.5) / n
        self._judged = max(1, round(n * config.risk_level))
        self.optimizer = torch.optim.Adam(
            self.online.parameters(), lr=config.learning_rate
        )
        self.replay = ReplayBuffer(config.replay_capacity, obs_dim, n_actions, device)

        def compiled(function):
            return torch.compile(function, fullgraph=True, disable=not compile)

        self._greedy = compiled(self._greedy_action)
        self._loss = compiled(self._td_loss)

    @property
    def epsilon(self) -> float:
        """Exploration rate, which falls linearly with env_steps."""
        c = self.config
        return self._decay(c.epsilon_start, c.epsilon_end, c.epsilon_decay_steps)

    @property
    def learning_rate(self) -> float:
        """Learning rate, which falls linearly with env_steps."""
        c = self.config
        return self._decay(
            c.learning_rate, c.learning_rate_end, c.learning_rate_decay_steps
        )

    def _decay(self, start: float, end: float, steps: int) -> float:
        return start + min(self.env_steps / steps, 1.0) * (end - start)

    @torch.no_grad()
    def act(
        self, obs: torch.Tensor, legal: torch.Tensor, epsilon: float = 0.0
    ) -> torch.Tensor:
        """Choose the best legal action, or a random legal one with rate epsilon.

        Columns of obs past obs_dim are ignored.
        """
        action = self._greedy(obs[:, : self.obs_dim], legal)
        if epsilon == 0.0:
            return action
        noise = torch.rand(legal.shape, device=obs.device, generator=self.generator)
        random_action = noise.masked_fill(~legal, -1.0).argmax(dim=1)
        explore = torch.rand(len(obs), device=obs.device, generator=self.generator)
        return torch.where(explore < epsilon, random_action, action)

    @torch.no_grad()
    def expect(self, obs: torch.Tensor, legal: torch.Tensor) -> torch.Tensor:
        """Return the reward expected from the best legal action.

        Columns of obs past obs_dim are ignored.
        """
        return self._values(obs[:, : self.obs_dim], legal).amax(dim=1)

    def update(self) -> torch.Tensor:
        """Take one gradient step on a replayed batch and return the loss."""
        batch = self.replay.sample(self.config.batch_size, self.generator)
        loss = self._loss(batch)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), self.config.grad_clip)
        for group in self.optimizer.param_groups:
            group["lr"] = self.learning_rate
        self.optimizer.step()
        with torch.no_grad():
            torch._foreach_lerp_(
                list(self.target.parameters()),
                list(self.online.parameters()),
                self.config.target_tau,
            )
        return loss.detach()

    def save(self, path: Path) -> None:
        """Save everything needed to resume or evaluate, except the replay buffer."""
        path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint = {
            "obs_dim": self.obs_dim,
            "n_actions": self.n_actions,
            "config": asdict(self.config),
            "env_steps": self.env_steps,
            "online": self.online.state_dict(),
            "target": self.target.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "generator": self.generator.get_state(),
            "device": self.generator.device.type,
        }
        # Write to a temporary file first, so a crash never leaves half a checkpoint
        temporary = path.with_suffix(".tmp")
        torch.save(checkpoint, temporary)
        temporary.replace(path)

    @classmethod
    def load(cls, path: Path, device: torch.device, compile: bool = True) -> Self:
        """Load a saved agent, on the same or another device."""
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        agent = cls(
            checkpoint["obs_dim"],
            checkpoint["n_actions"],
            ModelConfig(**checkpoint["config"]),
            device,
            seed=0,
            compile=compile,
        )
        agent.env_steps = checkpoint["env_steps"]
        agent.online.load_state_dict(checkpoint["online"])
        agent.target.load_state_dict(checkpoint["target"])
        agent.optimizer.load_state_dict(checkpoint["optimizer"])
        if checkpoint["device"] == device.type:
            agent.generator.set_state(checkpoint["generator"])
        return agent

    def _quantiles(self, network: nn.Module, obs: torch.Tensor) -> torch.Tensor:
        """Return [N, actions, quantiles] predicted outcomes."""
        return network(obs).view(len(obs), self.n_actions, -1)

    def _values(self, obs: torch.Tensor, legal: torch.Tensor) -> torch.Tensor:
        """Return the average over each legal action's judged outcomes."""
        outcomes = self._quantiles(self.online, obs)
        if self._judged < self.config.quantiles:
            outcomes = outcomes.sort(dim=2).values[:, :, : self._judged]
        return outcomes.mean(dim=2).masked_fill(~legal, -torch.inf)

    def _greedy_action(self, obs: torch.Tensor, legal: torch.Tensor) -> torch.Tensor:
        """Choose the legal action with the best average over its judged outcomes."""
        return self._values(obs, legal).argmax(dim=1)

    def _td_loss(self, batch: Batch) -> torch.Tensor:
        """Quantile Huber loss: the online net picks the next action, the target rates it."""
        row = torch.arange(len(batch.action), device=batch.action.device)
        with torch.no_grad():
            best = self._greedy_action(batch.next_obs, batch.next_legal)
            later = self._quantiles(self.target, batch.next_obs)[row, best]
            later = torch.where(batch.done[:, None], 0, later)
            goal = batch.reward[:, None] + self.config.gamma * later
        predicted = self._quantiles(self.online, batch.obs)[row, batch.action]

        # Every goal against every prediction: [N, goals, predictions]
        error = goal[:, :, None] - predicted[:, None, :]
        huber = F.smooth_l1_loss(error, torch.zeros_like(error), reduction="none")
        weight = (self._levels - (error.detach() < 0).float()).abs()
        return (weight * huber).sum(dim=2).mean()
