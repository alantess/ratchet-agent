from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path
from typing import Any, get_origin, get_type_hints

import yaml

PROJECT = Path(__file__).resolve().parents[4]
CONFIG_PATH = Path(__file__).with_name("rl_model_config.yaml")


@dataclass(frozen=True)
class DataConfig:
    root: str
    first_height: int
    last_height: int | None
    window_blocks: int
    max_quiet_s: int
    train_share: float
    margin_h: float
    cutoff_tail_vb: int


@dataclass(frozen=True)
class TapeConfig:
    tick_s: int
    rate_bins: int
    rate_min: float
    rate_max: float
    start_window_s: int
    start_pool: int


@dataclass(frozen=True)
class BlockConfig:
    mean_gap_s: float
    capacity_vb: int
    contested_rate: float
    lag_s: int


@dataclass(frozen=True)
class EpisodeConfig:
    deadlines: list[int]
    step_s: int
    low_start_share: float
    min_increment: float
    depths_mvb: list[float]
    reference_depth_mvb: float
    baseline_depth_mvb: float
    baseline_window_s: int
    miss_factor: float


@dataclass(frozen=True)
class EnvConfig:
    n_envs: int
    data: DataConfig
    tape: TapeConfig
    blocks: BlockConfig
    episode: EpisodeConfig


@dataclass(frozen=True)
class GBDTConfig:
    enabled: bool
    episodes: int
    n_trees: int
    max_depth: int
    learning_rate: float


@dataclass(frozen=True)
class ModelConfig:
    hidden: list[int]
    gamma: float
    learning_rate: float
    learning_rate_end: float
    learning_rate_decay_steps: int
    batch_size: int
    replay_capacity: int
    learning_starts: int
    updates_per_step: int
    target_tau: float
    quantiles: int
    risk_level: float
    grad_clip: float
    epsilon_start: float
    epsilon_end: float
    epsilon_decay_steps: int


@dataclass(frozen=True)
class TrainConfig:
    total_env_steps: int
    eval_every_steps: int
    eval_episodes: int


@dataclass(frozen=True)
class OnlineConfig:
    run_dir: str
    first_update_blocks: int
    update_every_blocks: int
    update_every_hours: float
    summary_every_blocks: int
    compare_blocks: int
    agents_per_update: int
    poll_s: int


@dataclass(frozen=True)
class Config:
    """Mirror of rl_model_config.yaml, where each setting is explained."""

    seed: int
    device: str
    compile: bool
    run_dir: str
    env: EnvConfig
    gbdt: GBDTConfig
    model: ModelConfig
    train: TrainConfig
    online: OnlineConfig


def _build(kind: type, values: Any, path: str) -> Any:
    """Turn a YAML section into its dataclass, rejecting anything unexpected."""
    names = {field.name for field in fields(kind)}
    if not isinstance(values, dict) or values.keys() != names:
        given = values.keys() if isinstance(values, dict) else set()
        raise ValueError(
            f"{path}: missing {sorted(names - given)}, unknown {sorted(given - names)}"
        )
    built = {}
    for name, hint in get_type_hints(kind).items():
        value = values[name]
        if is_dataclass(hint):
            value = _build(hint, value, f"{path}.{name}")
        elif hint is float and type(value) is int:
            value = float(value)
        elif get_origin(hint) is list:
            if not isinstance(value, list) or any(isinstance(v, str) for v in value):
                raise TypeError(f"{path}.{name}: expected {hint}, got {value!r}")
        elif not isinstance(value, hint) or (hint is int and type(value) is bool):
            raise TypeError(f"{path}.{name}: expected {hint}, got {value!r}")
        built[name] = value
    return kind(**built)


def load_config(path: Path = CONFIG_PATH) -> Config:
    """Read and check the config file."""
    config = _build(Config, yaml.safe_load(path.read_text()), "config")
    episode = config.env.episode
    if episode.reference_depth_mvb not in episode.depths_mvb:
        raise ValueError("reference_depth_mvb must be one of depths_mvb")
    if episode.baseline_depth_mvb not in episode.depths_mvb:
        raise ValueError("baseline_depth_mvb must be one of depths_mvb")
    if episode.depths_mvb != sorted(episode.depths_mvb):
        raise ValueError("depths_mvb must be sorted")
    return config
