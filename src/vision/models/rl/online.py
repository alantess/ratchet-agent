import argparse
import dataclasses
import json
import shutil
import subprocess
import sys
import time
import warnings
from pathlib import Path
from typing import NamedTuple, Self

import polars as pl
import torch
from rich.console import Console
from rich.progress import Progress
from satspuddle.utils.storage import Table, load_table

from vision.models.rl.config import CONFIG_PATH, PROJECT, Config, load_config
from vision.models.rl.display import LOST_NOTE, results_table, summary_panel
from vision.models.rl.env import FeeBumpEnv
from vision.models.rl.forest import Forest
from vision.models.rl.plots import SAVED_RANGE, save_plots
from vision.models.rl.policies import (
    ForecastPolicy,
    Policy,
    Result,
    Schedule,
    calibrate,
    evaluate,
    fit_forecast,
    hindsight_costs,
    lost,
)
from vision.models.rl.qrdqn import QRDQN
from vision.models.rl.tape import Recording, Tape, load_recording
from vision.models.rl.train import CHECK_SEED, FINAL_SEED, train_step


class Models(NamedTuple):
    """Everything one update produces, all from the same blocks."""

    forest: Forest
    with_gbdt: QRDQN
    without_gbdt: QRDQN
    rule: ForecastPolicy
    schedule: Schedule

    def agents(self) -> dict[str, QRDQN]:
        """Return the trained agents by name."""
        return {
            "QR-DQN + GBDT": self.with_gbdt,
            "QR-DQN without GBDT": self.without_gbdt,
        }

    def policies(self) -> dict[str, Policy]:
        """Return the strategies to compare. All expect a state with the forest."""
        agents = {name: agent.act for name, agent in self.agents().items()}
        return {**agents, "GBDT rule": self.rule, "Fixed schedule": self.schedule}

    def save(self, folder: Path) -> None:
        """Save all weights in one folder."""
        self.with_gbdt.save(folder / "qrdqn_gbdt.pt")
        self.without_gbdt.save(folder / "qrdqn.pt")
        gbdt = {
            "forest": self.forest._asdict(),
            "future": self.rule.future,
            "schedule": self.schedule.actions,
        }
        torch.save(gbdt, folder / "gbdt.pt")

    @classmethod
    def load(cls, folder: Path, config: Config, device: torch.device) -> Self:
        """Load the weights saved by an earlier update."""
        gbdt = torch.load(folder / "gbdt.pt", map_location=device)
        episode = config.env.episode
        return cls(
            Forest(**gbdt["forest"]),
            QRDQN.load(folder / "qrdqn_gbdt.pt", device, compile=False),
            QRDQN.load(folder / "qrdqn.pt", device, compile=False),
            ForecastPolicy(episode, gbdt["future"]),
            Schedule(episode, gbdt["schedule"]),
        )


def test(
    config: Config, models: Models, tape: Tape, device: torch.device
) -> tuple[dict[str, Result], dict]:
    """Score saved models on blocks they have never seen.

    Returns the results per strategy and what to keep of them in the history.
    """

    def make_env(recorded: bool) -> FeeBumpEnv:
        return FeeBumpEnv(
            config.env,
            tape,
            models.forest,
            device,
            FINAL_SEED,
            recorded=recorded,
            n_envs=config.train.eval_episodes,
            compile=False,
        )

    env, simulated = make_env(True), make_env(False)
    if models.with_gbdt.obs_dim != env.obs_dim:
        raise ValueError("The state changed since the last update: use a new run_dir.")
    policies = models.policies()
    results = {name: evaluate(env, policy) for name, policy in policies.items()}
    costs = hindsight_costs(env)
    obs, legal, _ = env.look()
    baseline, deadline = env.state.baseline, env.state.blocks_left
    best = 1 - costs.amin(dim=1) / baseline
    scores = {}
    for name, result in results.items():
        scores[name] = _scores(result) | {
            "lost": lost(result, costs, baseline),
            # The same transactions with random blocks, as in training
            "simulated": evaluate(simulated, policies[name]).saved.mean().item(),
        }
    for name, agent in models.agents().items():
        scores[name]["expected"] = agent.expect(obs, legal).mean().item()
    blocks = tape.next_block[tape.starts[: int(tape.n_starts)]].unique()
    return results, {
        "tested_blocks": len(blocks),
        "needed": tape.block_cutoff[blocks].tolist(),
        "hindsight": best.mean().item(),
        "hindsight_deadlines": _by_deadline(best, deadline),
        "hindsight_blocks": (costs.argmin(dim=1) + 1).float().mean().item(),
        "calibration": calibrate(env).tolist(),
        "scores": scores,
    }


def _by_deadline(values: torch.Tensor, deadline: torch.Tensor) -> dict[str, float]:
    """Return the average of values for each deadline."""
    return {
        str(d): values[deadline == d].mean().item() for d in deadline.unique().tolist()
    }


def _scores(result: Result) -> dict:
    """Return the averages of one strategy and the numbers behind its plots."""
    low, high = SAVED_RANGE
    saved = result.saved.clamp(low, high)
    return {
        "saved": result.saved.mean().item(),
        "paid": result.average_paid(),
        "missed": result.missed.float().mean().item(),
        "bumps": result.bumps.mean().item(),
        "blocks": result.blocks.mean().item(),
        "histogram": saved.histc(bins=30, min=low, max=high).tolist(),
        "deadlines": _by_deadline(result.saved, result.deadline),
        "actions": result.actions.tolist(),
    }


def retrain(
    config: Config, recording: Recording, device: torch.device, console: Console
) -> tuple[Models, dict[str, list[float]]]:
    """Rebuild every model from all blocks recorded so far.

    Returns the models and, per kind of agent, the check score of every one trained.
    """
    tape = recording.section(0, len(recording.usable) - recording.margin)
    if tape is None:
        raise ValueError("Not enough recorded blocks to train on yet.")
    episodes = config.train.eval_episodes
    with console.status("Fitting the GBDT and tuning the simple strategies"):
        forest = fit_forecast(config, tape, device)

        def make_env(seed: int, **options) -> FeeBumpEnv:
            return FeeBumpEnv(config.env, tape, forest, device, seed, **options)

        tuning = make_env(CHECK_SEED, n_envs=episodes, compile=config.compile)
        rule, schedule = ForecastPolicy.tune(tuning), Schedule.tune(tuning)

    env = make_env(0, compile=config.compile)
    check = make_env(CHECK_SEED, recorded=True, n_envs=episodes, compile=False)
    agents, checks = [], {}
    with Progress(console=console, transient=True) as progress:
        for name, size in (
            ("QR-DQN + GBDT", env.obs_dim),
            ("QR-DQN without GBDT", env.obs_dim - env.n_actions),
        ):
            candidates = []
            for i in range(config.online.agents_per_update):
                seed = config.seed + 100 * recording.last_height + i
                agent = QRDQN(
                    size, env.n_actions, config.model, device, seed, config.compile
                )
                env.seed(seed)
                obs, legal = env.reset()
                total = config.train.total_env_steps
                task = progress.add_task(f"Training {name} #{i + 1}", total=total)
                while agent.env_steps < total:
                    obs, legal, _ = train_step(agent, env, obs, legal)
                    progress.update(task, completed=agent.env_steps)
                saved = evaluate(check, agent.act).saved.mean().item()
                candidates.append((saved, i, agent))
            agents.append(max(candidates)[2])
            checks[name] = [saved for saved, _, _ in candidates]
    return Models(forest, *agents, rule, schedule), checks


def update(
    config: Config, config_path: Path, last_block: int, console: Console
) -> None:
    """Test the saved models on the blocks up to last_block, then retrain and save."""
    started = time.perf_counter()
    device = torch.device(config.device)
    run_dir = PROJECT / config.online.run_dir
    history = read_history(run_dir)
    data = dataclasses.replace(config.env.data, last_height=last_block)
    with console.status("Rebuilding the mempool from the recorded data"):
        recording = load_recording(dataclasses.replace(config.env, data=data), device)
    first, last = recording.first_height, recording.last_height
    entry = {
        "first_block": first,
        "last_block": last,
        "last_time": recording.last_time,
        "saved": f"saved/block_{last}",
        "tested_blocks": 0,
        "needed": [],
        "scores": {},
    }

    if history:
        before = history[-1]
        if last <= before["last_block"]:
            raise ValueError(f"No complete data after block {last:,} yet.")
        seen = (before["last_time"] - recording.first_time) // config.env.tape.tick_s
        new = recording.section(seen + 1, len(recording.usable))
        if new is None:
            console.print("No whole episode fits in the new blocks yet: not tested.")
        else:
            models = Models.load(run_dir / before["saved"], config, device)
            results, record = test(config, models, new, device)
            entry |= record
            title = f"New blocks {before['last_block'] + 1:,}-{last:,}, tested first"
            causes = {name: score["lost"] for name, score in record["scores"].items()}
            table = results_table(
                title, results, record["hindsight"], LOST_NOTE, causes
            )
            console.print(table)
            del models

    models, entry["checks"] = retrain(config, recording, device, console)
    folder = run_dir / entry["saved"]
    models.save(folder)
    shutil.copy(config_path, folder / "config.yaml")
    entry["seconds"] = round(time.perf_counter() - started)
    history.append(entry)
    write_history(run_dir, history)
    save_plots(history, config, run_dir / "plots")
    console.print(
        f"[green]Trained on blocks {first:,}-{last:,}[/] in "
        f"{time.perf_counter() - started:.0f} s, saved to {folder}"
    )


def read_history(run_dir: Path) -> list[dict]:
    """Return one entry per update so far, oldest first."""
    path = run_dir / "history.json"
    return json.loads(path.read_text()) if path.exists() else []


def write_history(run_dir: Path, history: list[dict]) -> None:
    """Save the history through a temporary file, so a crash never leaves half."""
    temporary = run_dir / "history.tmp"
    temporary.write_text(json.dumps(history, indent=1))
    temporary.replace(run_dir / "history.json")


def summarise(config: Config, run_dir: Path, console: Console) -> None:
    """Print and save a summary once enough blocks have passed since the last one."""
    history = read_history(run_dir)
    folder = run_dir / "summaries"
    folder.mkdir(exist_ok=True)
    done = [int(path.stem.removeprefix("block_")) for path in folder.glob("block_*")]
    since = max(done, default=history[0]["last_block"])
    last = history[-1]["last_block"]
    if last - since < config.online.summary_every_blocks:
        return
    panel = summary_panel(history, since, config.online)
    console.print(panel)
    with (folder / f"block_{last}.txt").open("w") as file:
        Console(file=file, width=100).print(panel)


def next_update(config: Config, history: list[dict]) -> tuple[int | None, str]:
    """Return the block to update at, or None and what we are waiting for."""
    data, online = config.env.data, config.online
    root = PROJECT / data.root
    newest = pl.col("height", "time").max()
    tip, tip_time = (
        load_table(root, Table.MEMPOOL_STATS).select(newest).collect().row(0)
    )
    if history:
        last, last_time = history[-1]["last_block"], history[-1]["last_time"]
        wanted = online.update_every_blocks
    else:
        last, last_time, wanted = data.first_height, None, online.first_update_blocks

    # A snapshot at height h holds everything up to block h - 1
    block = pl.col("height") - 1
    due = block - last >= wanted
    if last_time is not None:
        waited = pl.col("time") - last_time >= online.update_every_hours * 3600
        due = due | (waited & (block > last))
    ready = (
        load_table(root, Table.MEMPOOL)
        .filter(due, block <= tip)
        .select(block.min())
        .collect()
        .item()
    )
    quiet = (time.time() - tip_time) / 60
    waiting = f"Block {tip:,}: {tip - last} of {wanted} new blocks for the next update"
    if tip - last >= wanted:
        waiting += ", waiting for the hourly snapshot"
    if quiet > 90:
        waiting += (
            f". [red]No new block for {quiet:.0f} min: is store_blocks.py running?[/]"
        )
    return ready, waiting


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Keep testing, retraining and saving the models as blocks come in."
    )
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument(
        "--catch-up", action="store_true", help="stop once all recorded data is used"
    )
    parser.add_argument("--update", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()

    warnings.filterwarnings("ignore", module="triton")
    console = Console()
    config = load_config(args.config)
    if args.update is not None:
        try:
            update(config, args.config, args.update, console)
        except KeyboardInterrupt:
            sys.exit(130)
        return

    # Each update runs in its own process, which frees the GPU in between
    run_dir = PROJECT / config.online.run_dir
    command = [sys.executable, "-m", "vision.models.rl.online"]
    command += ["--config", str(args.config), "--update"]
    console.print(f"Live training in {run_dir}. Ctrl+C stops; run again to continue.")
    try:
        while True:
            block, waiting = next_update(config, read_history(run_dir))
            if block is not None:
                console.rule(f"Update at block {block:,}")
                done = subprocess.run([*command, str(block)], check=False)
                if done.returncode == 0:
                    summarise(config, run_dir, console)
                    continue
                console.print("[red]Update failed, see above. Trying again soon.[/]")
            if args.catch_up:
                console.print(waiting)
                return
            with console.status(waiting):
                time.sleep(config.online.poll_s)
    except KeyboardInterrupt:
        console.print("Stopped. Run the same command to continue.")


if __name__ == "__main__":
    main()
