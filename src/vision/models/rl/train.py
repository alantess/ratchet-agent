import argparse
import shutil
import time
import warnings
from pathlib import Path

import torch
from rich.console import Console

from vision.models.rl.config import CONFIG_PATH, PROJECT, Config, load_config
from vision.models.rl.display import (
    TrainingDisplay,
    episode_table,
    header,
    results_table,
)
from vision.models.rl.env import FeeBumpEnv
from vision.models.rl.forest import Forest
from vision.models.rl.policies import (
    ForecastPolicy,
    Policy,
    Schedule,
    evaluate,
    fit_forecast,
    hindsight,
    never_bump,
)
from vision.models.rl.qrdqn import QRDQN, Batch
from vision.models.rl.tape import Tape, load_recording

CHECK_SEED, FINAL_SEED = 1001, 1002  # kept apart from training


def train_step(
    agent: QRDQN, env: FeeBumpEnv, obs: torch.Tensor, legal: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
    """Act once in every env, then learn; return obs, legal and the losses."""
    action = agent.act(obs, legal, agent.epsilon)
    step = env.step(action)
    # Where done, step.obs is the next episode's, and the target ignores it
    n = agent.obs_dim
    agent.replay.add(
        Batch(obs[:, :n], action, step.reward, step.done, step.obs[:, :n], step.legal)
    )
    agent.env_steps += env.n_envs
    losses = []
    if agent.replay.size >= agent.config.learning_starts:
        losses = [agent.update() for _ in range(agent.config.updates_per_step)]
    return step.obs, step.legal, losses


def train(
    config: Config,
    agent: QRDQN,
    env: FeeBumpEnv,
    check: FeeBumpEnv,
    baselines: dict[str, Policy],
    run_dir: Path,
    console: Console,
) -> None:
    """Train on random blocks, checking and saving the agent along the way."""
    settings = config.train
    display = TrainingDisplay(
        console,
        settings.total_env_steps,
        {name: evaluate(check, policy) for name, policy in baselines.items()},
    )
    next_check = agent.env_steps + settings.eval_every_steps
    losses: list[torch.Tensor] = []
    obs, legal = env.reset()
    with display.live:
        started, first_step = time.perf_counter(), agent.env_steps
        while agent.env_steps < settings.total_env_steps:
            obs, legal, new_losses = train_step(agent, env, obs, legal)
            losses += new_losses

            finished = agent.env_steps >= settings.total_env_steps
            if losses and (finished or agent.env_steps >= next_check):
                next_check += settings.eval_every_steps
                agent.save(run_dir / "last.pt")
                loss = torch.stack(losses).mean()
                result = evaluate(check, agent.act)
                display.add(agent.env_steps, agent.epsilon, loss, result)
                losses.clear()
            if finished or agent.env_steps // env.n_envs % 100 == 0:
                elapsed = time.perf_counter() - started
                speed = (agent.env_steps - first_step) / elapsed
                display.advance(agent.env_steps, speed)


def final_report(
    config: Config,
    agent: QRDQN,
    forest: Forest | None,
    held_out: Tape,
    first_time: int,
    baselines: dict[str, Policy],
    console: Console,
) -> None:
    """Score everything on held-out recorded blocks and show one episode."""
    env = FeeBumpEnv(
        config.env,
        held_out,
        forest,
        agent.generator.device,
        seed=FINAL_SEED,
        recorded=True,
        n_envs=config.train.eval_episodes,
        compile=config.compile,
    )
    policies = {"QR-DQN": agent.act, **baselines}
    results = {name: evaluate(env, policy) for name, policy in policies.items()}

    # Episodes that start close together share the same blocks, so compare by window
    schedule, trained = results["Best fixed schedule"], results["QR-DQN"]
    window = trained.start // 7200
    wins = [
        (trained.saved[window == w].mean() > schedule.saved[window == w].mean()).item()
        for w in window.unique()
    ]
    console.print(
        results_table(
            "Final score: held-out recorded blocks, never used in training",
            results,
            hindsight(env).mean().item(),
            f"QR-DQN beat the schedule in {sum(wins)} of {len(wins)} two-hour windows",
        )
    )

    # Replay the first of those episodes in which the agent bumped more than once
    show = FeeBumpEnv(
        config.env,
        held_out,
        forest,
        agent.generator.device,
        seed=FINAL_SEED,
        recorded=True,
        n_envs=1,
        compile=False,
    )
    show.seed(FINAL_SEED, first_env=int((trained.bumps > 1).int().argmax()))
    console.print(episode_table(show, agent.act, first_time, "QR-DQN: one episode"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the fee-bumping agent.")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true", help="continue from last.pt")
    mode.add_argument("--evaluate", action="store_true", help="only score last.pt")
    mode.add_argument("--fresh", action="store_true", help="replace an earlier run")
    args = parser.parse_args()

    warnings.filterwarnings("ignore", module="triton")
    console = Console()
    config = load_config(args.config)
    device = torch.device(config.device)
    run_dir = PROJECT / config.run_dir
    saved = args.resume or args.evaluate
    if saved and not (run_dir / "last.pt").exists():
        parser.error(f"no saved model in {run_dir}")
    if not saved and not args.fresh and (run_dir / "last.pt").exists():
        parser.error(f"{run_dir} already has a model: add --resume or --fresh")

    with console.status("Rebuilding the mempool from the recorded data"):
        recording = load_recording(config.env, device)
        train_tape, held_out = recording.splits()
    forest = None
    if saved:
        forest = torch.load(run_dir / "forest.pt", map_location=device)
        forest = Forest(**forest) if forest else None
    elif config.gbdt.enabled:
        with console.status("Fitting the GBDT forecast"):
            forest = fit_forecast(config, train_tape, device)

    def make_env(seed: int, recorded: bool, n_envs: int) -> FeeBumpEnv:
        return FeeBumpEnv(
            config.env,
            train_tape,
            forest,
            device,
            seed,
            recorded,
            n_envs,
            config.compile,
        )

    if saved:
        agent = QRDQN.load(run_dir / "last.pt", device, config.compile)
    env_steps = agent.env_steps if saved else 0
    if args.resume and env_steps >= config.train.total_env_steps:
        parser.error("this run is finished: raise total_env_steps or use --fresh")
    env = make_env(config.seed + env_steps, False, config.env.n_envs)
    if not saved:
        agent = QRDQN(
            env.obs_dim,
            env.n_actions,
            config.model,
            device,
            config.seed,
            config.compile,
        )
        run_dir.mkdir(parents=True, exist_ok=True)
        torch.save(forest._asdict() if forest else None, run_dir / "forest.pt")
        shutil.copy(args.config, run_dir / "config.yaml")

    console.print(
        header(
            {
                "Data": f"blocks {recording.first_height:,}-{recording.last_height:,}",
                "Starting points": f"{int(train_tape.n_starts):,} train, "
                f"{int(held_out.n_starts):,} held out",
                "State": f"{env.obs_dim} numbers"
                + (", including the GBDT forecast" if forest else ""),
                "Actions": f"hold, or bump to one of {env.n_actions - 1} prices",
                "Device": f"{torch.cuda.get_device_name(device)}"
                if device.type == "cuda"
                else "CPU",
                "Saved to": str(run_dir),
            }
        )
    )
    tuning = make_env(CHECK_SEED, False, config.train.eval_episodes)
    with console.status("Tuning the baselines"):
        baselines: dict[str, Policy] = {
            "Never bump": never_bump,
            "Best fixed schedule": Schedule.tune(tuning),
        }
        if forest is not None:
            baselines["GBDT forecast"] = ForecastPolicy.tune(tuning)

    if not args.evaluate:
        check = make_env(CHECK_SEED, True, config.train.eval_episodes)
        train(config, agent, env, check, baselines, run_dir, console)
        console.print()
    final_report(
        config, agent, forest, held_out, recording.first_time, baselines, console
    )


if __name__ == "__main__":
    main()
