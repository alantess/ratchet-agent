from datetime import datetime

import torch
from rich import box
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.table import Table

from vision.models.rl.config import OnlineConfig
from vision.models.rl.env import FeeBumpEnv, blocks_left_column
from vision.models.rl.policies import Policy, Result

SHOWN_DEPTHS = (0.05, 0.5, 1.0)
SAVED_NOTE = "Saved: against the usual next-block fee, a miss counts as -200% or worse"
LOST_NOTE = (
    "Points lost against perfect hindsight. Overbid: paid more than its block needed.\n"
    "Wrong block: got into a dearer block than the cheapest."
)
CAUSES = {"overbid": "Overbid", "timing": "Wrong block", "missed": "Missed"}


def results_table(
    title: str,
    results: dict[str, Result],
    best: float | None = None,
    caption: str = "",
    lost: dict[str, dict[str, float]] | None = None,
) -> Table:
    """Compare policies on the same episodes, best first.

    With lost, also show why each one is behind perfect hindsight.
    """
    table = Table(title=title, caption=caption)
    table.add_column("Policy", style="cyan", no_wrap=True)
    table.add_column("Saved", justify="right", style="bold")
    table.add_column("Paid (sat/vB)", justify="right")
    table.add_column("Missed", justify="right")
    table.add_column("Bumps", justify="right")
    table.add_column("Paid more than", justify="right")
    shown = ("overbid", "timing") if lost else ()
    for cause in shown:
        table.add_column(CAUSES[cause], justify="right")
    ranked = sorted(results.items(), key=lambda item: -item[1].saved.mean().item())
    for name, result in ranked:
        mined = (~result.missed).sum().clamp(min=1)
        table.add_row(
            name,
            f"{result.saved.mean():.1%}",
            f"{result.average_paid():.2f}",
            f"{result.missed.float().mean():.1%}",
            f"{result.bumps.mean():.1f}",
            f"{result.beaten.sum() / mined:.0%} of its block",
            *(f"{100 * lost[name][cause]:.1f} pts" for cause in shown),
        )
    if best is not None:
        table.add_section()
        table.add_row("Perfect hindsight", f"{best:.1%}", style="dim")
    return table


def episode_table(
    env: FeeBumpEnv, policy: Policy, first_time: int, title: str
) -> Table:
    """Play one episode in a single env and show every decision."""
    episode = env.config.episode
    depths = [depth for depth in episode.depths_mvb if depth in SHOWN_DEPTHS]
    table = Table(
        title=title,
        box=box.SIMPLE_HEAD,
        collapse_padding=True,
        pad_edge=False,
        caption="Left: blocks to the deadline. @d: fee rate d MvB deep in the mempool.\n"
        "Ahead: real MvB paying more. Chance: GBDT forecast for the next block.",
    )
    table.add_column("Time", style="dim", no_wrap=True)
    table.add_column("Left", justify="right", no_wrap=True)
    for depth in depths:
        table.add_column(f"@{depth}", justify="right", style="dim", no_wrap=True)
    table.add_column("Fee", justify="right", style="cyan", no_wrap=True)
    table.add_column("Ahead", justify="right", no_wrap=True)
    if env.forest is not None:
        table.add_column("Chance", justify="right", no_wrap=True)
    table.add_column("Action", no_wrap=True)
    table.add_column("What happened", no_wrap=True)

    obs, legal = env.reset()
    n = len(episode.depths_mvb)
    done = False
    while not done:
        state = env.state
        _, _, rates = env.look()
        prices = env.prices()[0]
        action = policy(obs, legal)
        chosen = int(action[0])
        ahead = float(obs[0, n + 1]) * 2
        row = [
            datetime.fromtimestamp(first_time + int(state.time[0])).strftime(
                "%a %H:%M"
            ),
            str(int(state.blocks_left[0])),
            *(f"{prices[episode.depths_mvb.index(depth)]:.2f}" for depth in depths),
            f"{state.rate[0]:.2f}",
            f"{ahead:.2f}{'+' if ahead >= 4 else ''}",
        ]
        if env.forest is not None:
            row.append(f"{obs[0, blocks_left_column(episode) + 1 + chosen]:.0%}")
        row.append(
            f"[yellow]bump to {rates[0, chosen]:.2f}[/]" if chosen else "[dim]hold[/]"
        )

        step = env.step(action)
        obs, legal, info = step.obs, step.legal, step.info
        done = bool(step.done[0])
        needed = f"(needed {info.cutoff[0]:.2f})"
        if info.mined[0]:
            row.append(f"[green]MINED at {info.rate[0]:.2f}[/] {needed}")
        elif done:
            row.append(f"[red]DEADLINE MISSED[/] {needed}")
        elif info.block[0]:
            row.append(f"not mined {needed}")
        else:
            row.append("[dim]no block yet[/]")
        table.add_row(*row)
    return table


class TrainingDisplay:
    """Live view of training: a progress bar and one table row per evaluation."""

    def __init__(
        self, console: Console, total_steps: int, baselines: dict[str, Result]
    ) -> None:
        self.progress = Progress(
            TextColumn("[bold]Training"),
            BarColumn(),
            MofNCompleteColumn(),
            TextColumn("env steps, [cyan]{task.fields[speed]}"),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            console=console,
        )
        self.task = self.progress.add_task("", total=total_steps, speed="")
        self.table = Table(
            title="Check on recorded blocks from the training period",
            caption=f"{SAVED_NOTE}. Stored in last.pt at every check",
        )
        for name in (
            "Env steps",
            "Exploring",
            "Loss",
            "Saved",
            "Paid",
            "Missed",
            "Bumps",
            "vs schedule",
        ):
            self.table.add_column(name, justify="right", no_wrap=True)
        self.schedule = baselines["Best fixed schedule"].saved.mean().item()
        for name, result in baselines.items():
            self.table.add_row(name, "", "", *self._scores(result), style="dim")
        self.table.add_section()
        self.live = Live(Group(self.table, self.progress), console=console)

    def _scores(self, result: Result) -> list[str]:
        saved = result.saved.mean().item()
        change = 100 * (saved - self.schedule)
        color = "green" if change > 0 else "red"
        return [
            f"[bold]{saved:.1%}[/]",
            f"{result.average_paid():.2f}",
            f"{result.missed.float().mean():.1%}",
            f"{result.bumps.mean():.1f}",
            f"[{color}]{change:+.1f} pts[/]",
        ]

    def advance(self, env_steps: int, speed: float) -> None:
        """Move the progress bar."""
        self.progress.update(
            self.task, completed=env_steps, speed=f"{speed / 1e6:.1f}M steps/s"
        )

    def add(
        self,
        env_steps: int,
        epsilon: float,
        loss: torch.Tensor,
        result: Result,
    ) -> None:
        """Add one evaluation to the table."""
        self.table.add_row(
            f"{env_steps / 1e6:.1f}M",
            f"{epsilon:.0%}",
            f"{loss:.5f}",
            *self._scores(result),
        )


def header(lines: dict[str, str]) -> Panel:
    """Summarise the run."""
    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="cyan")
    grid.add_column()
    for name, value in lines.items():
        grid.add_row(name, value)
    return Panel(grid, title="Fee-bumping QR-DQN", expand=False)


def newest_rounds(history: list[dict], blocks: int) -> list[dict]:
    """Return the tested updates within the newest blocks."""
    first = history[-1]["last_block"] - blocks
    return [r for r in history if r["scores"] and r["last_block"] > first]


def _average(rounds: list[dict], name: str, key: str) -> float:
    """Average one score over updates, weighted by the blocks each was tested on."""
    blocks = sum(r["tested_blocks"] for r in rounds)
    return sum(r["scores"][name][key] * r["tested_blocks"] for r in rounds) / blocks


def _behind(rounds: list[dict], name: str) -> str:
    """Say how far name is behind perfect hindsight, and why."""
    blocks = sum(r["tested_blocks"] for r in rounds)
    points = {
        cause: sum(
            100 * r["scores"][name]["lost"][cause] * r["tested_blocks"] for r in rounds
        )
        / blocks
        for cause in CAUSES
    }
    causes = ", ".join(f"{points[c]:.1f} {CAUSES[c].lower()}" for c in CAUSES)
    return f"{name} by {sum(points.values()):.1f} points: {causes}"


def _compare(rounds: list[dict], name: str, other: str) -> str:
    """Say how much more name saves than other, and whether that is clear yet."""
    gaps = torch.tensor(
        [r["scores"][name]["saved"] - r["scores"][other]["saved"] for r in rounds]
    )
    change = _average(rounds, name, "saved") - _average(rounds, other, "saved")
    clear = len(gaps) >= 6 and gaps.mean().abs() > 2.5 * gaps.std() / len(gaps) ** 0.5
    return f"{100 * change:+.1f} points saved" + (
        " (clear)" if clear else " (too early to tell)"
    )


def summary_panel(history: list[dict], since: int, config: OnlineConfig) -> Panel:
    """Summarise the updates after block since, and rank the strategies overall."""
    last = history[-1]["last_block"]
    recent = newest_rounds(history, last - since)
    overall = newest_rounds(history, config.compare_blocks)
    title = f"Summary: blocks {since + 1:,}-{last:,}"
    if not recent:
        return Panel("No new blocks tested yet.", title=title, expand=False)

    names = sorted(recent[0]["scores"], key=lambda n: -_average(overall, n, "saved"))
    table = Table(box=box.SIMPLE_HEAD, pad_edge=False)
    table.add_column("Strategy", style="cyan", no_wrap=True)
    for period in ("These blocks", "Overall"):
        table.add_column(f"{period}: saved", justify="right", style="bold")
        table.add_column("paid", justify="right")
        table.add_column("missed", justify="right")
    for name in names:
        row = []
        for rounds in (recent, overall):
            row.append(f"{_average(rounds, name, 'saved'):.1%}")
            row.append(f"{_average(rounds, name, 'paid'):.2f}")
            row.append(f"{_average(rounds, name, 'missed'):.1%}")
        table.add_row(f"{name}{' *' if name == names[0] else ''}", *row)

    notes = Table.grid(padding=(0, 2))
    notes.add_column(style="cyan")
    notes.add_column()
    blocks = sum(r["tested_blocks"] for r in overall)
    needed = [rate for r in recent for rate in r["needed"]]
    middle = torch.tensor(needed).median()
    notes.add_row("Tested on", f"{blocks} blocks overall, none seen in training")
    notes.add_row(
        "Fee needed", f"median {middle:.2f}, highest {max(needed):.2f} sat/vB"
    )
    notes.add_row("Behind hindsight", _behind(overall, names[0]))
    notes.add_row(
        "GBDT in the state", _compare(overall, "QR-DQN + GBDT", "QR-DQN without GBDT")
    )
    notes.add_row(
        "QR-DQN vs GBDT rule", _compare(overall, "QR-DQN + GBDT", "GBDT rule")
    )
    notes.add_row("Newest weights", history[-1]["saved"])
    caption = f"[dim]{SAVED_NOTE}.\nPaid: sat/vB when mined. * best overall.[/]"
    return Panel(Group(table, caption, "", notes), title=title, expand=False)
