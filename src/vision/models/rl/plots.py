from collections.abc import Callable
from pathlib import Path

import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, PercentFormatter, StrMethodFormatter

from vision.models.rl.config import Config
from vision.models.rl.display import newest_rounds

AGENT = "QR-DQN + GBDT"
COLORS = {
    AGENT: "#257de0",
    "QR-DQN without GBDT": "#f47230",
    "GBDT rule": "#00b894",
    "Fixed schedule": "#f2a600",
}
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#ffffff", "#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"]
)
SAVED_RANGE = (-2.0, 1.0)  # misses are at the low end or beyond it


def save_plots(history: list[dict], config: Config, folder: Path) -> None:
    """Draw the live tests so far in one picture, or nothing before the first test."""
    rounds = newest_rounds(history, config.online.compare_blocks)
    if not rounds:
        return
    figure = Figure(figsize=(16, 10), dpi=130, layout="constrained")
    rows = [[f"saved{i}"] * 2 + ["deadline"] * 2 + ["chance"] * 2 for i in range(4)]
    axes = figure.subplot_mosaic(rows + [["live"] * 3 + ["actions"] * 3] * 4)

    _savings([axes[f"saved{i}"] for i in range(4)], rounds)
    _deadlines(axes["deadline"], rounds)
    _calibration(axes["chance"], rounds)
    _live(axes["live"], [r for r in history if r["scores"]])
    _actions(axes["actions"], rounds, config.env.episode.depths_mvb)

    for name, ax in axes.items():
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#c2c2c2")
        ax.tick_params(colors=MUTED, length=0)
        ax.xaxis.label.set_color(MUTED)
        ax.yaxis.label.set_color(MUTED)
        ax.set_axisbelow(True)
        if name != "actions":
            ax.grid(axis="both" if name == "chance" else "y", color=GRID, linewidth=0.8)
    blocks = sum(r["tested_blocks"] for r in rounds)
    figure.suptitle(
        f"Live tests up to block {history[-1]['last_block']:,}: "
        f"{blocks} blocks, none seen in training",
        color=INK,
        fontsize=15,
        fontweight="bold",
    )
    lines, names = axes["live"].get_legend_handles_labels()
    figure.legend(lines, names, loc="outside lower center", ncols=5, frameon=False)
    folder.mkdir(exist_ok=True)
    figure.savefig(folder / f"block_{history[-1]['last_block']}.png")


def _pool(rounds: list[dict], read: Callable[[dict], list]) -> np.ndarray:
    """Add up counts over updates, weighted by the blocks each was tested on."""
    return sum(r["tested_blocks"] * np.array(read(r)) for r in rounds)


def _title(ax: Axes, text: str) -> None:
    ax.set_title(text, loc="left", color=INK, fontsize=12, fontweight="bold")


def _savings(axes: list[Axes], rounds: list[dict]) -> None:
    """Histogram of the saving per transaction, one row per strategy."""
    _title(axes[0], "How much do we save per transaction?")
    shares = {}
    for name in COLORS:
        counts = _pool(rounds, lambda r, name=name: r["scores"][name]["histogram"])
        shares[name] = counts / counts.sum()
    top = 1.15 * max(share.max() for share in shares.values())
    blocks = [r["tested_blocks"] for r in rounds]
    for ax, (name, share) in zip(axes, shares.items(), strict=True):
        edges = np.linspace(*SAVED_RANGE, len(share) + 1)
        width = edges[1] - edges[0]
        ax.bar(edges[:-1], share, 0.9 * width, align="edge", color=COLORS[name])
        saved, missed = (
            np.average([r["scores"][name][key] for r in rounds], weights=blocks)
            for key in ("saved", "missed")
        )
        label = f"{name}\naverage {saved:.0%}, missed {missed:.2%}"
        ax.text(0.02, 0.9, label, transform=ax.transAxes, va="top", color=INK)
        ax.set(xlim=SAVED_RANGE, ylim=(0, top))
        ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.tick_params(labelbottom=ax is axes[-1])
    axes[-1].set_xlabel(
        "Saved against the usual next-block fee (misses at the far left)"
    )


def _deadlines(ax: Axes, rounds: list[dict]) -> None:
    """Bars of the average saving for each deadline."""
    _title(ax, "Do shorter deadlines cost more?")
    deadlines = sorted(
        {d for r in rounds for d in r["scores"][AGENT]["deadlines"]}, key=int
    )
    width = 0.8 / len(COLORS)
    for i, (name, color) in enumerate(COLORS.items()):
        for j, deadline in enumerate(deadlines):
            tested = [r for r in rounds if deadline in r["scores"][name]["deadlines"]]
            saved = np.average(
                [r["scores"][name]["deadlines"][deadline] for r in tested],
                weights=[r["tested_blocks"] for r in tested],
            )
            bar = ax.bar(j + (i - 1.5) * width, saved, 0.9 * width, color=color)
            ax.bar_label(
                bar, fmt=lambda v: f"{100 * v:.0f}", color=INK, fontsize=9, padding=2
            )
    ax.set_xticks(range(len(deadlines)), [f"{d} block{'s' * (int(d) > 1)}" for d in deadlines])
    ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
    ax.set(xlabel="Deadline", ylabel="Average saving")


def _calibration(ax: Axes, rounds: list[dict]) -> None:
    """The GBDT's chances against how often bids really got mined."""
    _title(ax, "Is the GBDT's chance accurate?")
    tests, chance, mined = _pool(rounds, lambda r: r["calibration"]).T
    enough = tests >= 0.01 * tests.sum()
    chance, mined = (v[enough] / tests[enough] for v in (chance, mined))
    ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1.5, linestyle=(0, (4, 3)))
    ax.text(0, 0.93, "Dashed: a perfect forecast", color=MUTED)
    ax.plot(chance, mined, "o-", color=COLORS["GBDT rule"], linewidth=2, markersize=8)
    ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
    ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
    ax.set(xlabel="Predicted chance for the next block", ylabel="Really mined")


def _live(ax: Axes, rounds: list[dict]) -> None:
    """Lines of the average saving at each live update."""
    _title(ax, "Is it holding up on new blocks?")
    updates = [r["last_block"] for r in rounds]
    for name, color in COLORS.items():
        saved = [r["scores"][name]["saved"] for r in rounds]
        ax.plot(
            updates, saved, "o-", color=color, linewidth=2, markersize=6, label=name
        )
    best = [r["hindsight"] for r in rounds]
    style = {"color": MUTED, "linewidth": 1.5, "linestyle": (0, (4, 3))}
    ax.plot(updates, best, label="Perfect hindsight", **style)
    ax.xaxis.set_major_locator(MaxNLocator(6, integer=True))
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
    ax.set(xlabel="Tested up to block", ylabel="Average saving")


def _actions(ax: Axes, rounds: list[dict], depths: list[float]) -> None:
    """Heatmap of what the agent chooses for each number of blocks left."""
    _title(ax, f"What does {AGENT} do, and when?")
    # Columns count down to the deadline; rows go from hold to the highest price
    order = [0, *range(len(depths), 0, -1)]
    counts = _pool(rounds, lambda r: r["scores"][AGENT]["actions"])[:0:-1, order]
    share = (counts / counts.sum(axis=1, keepdims=True).clip(min=1)).T
    ax.imshow(share, cmap=BLUES, vmin=0, vmax=1, aspect="auto", origin="lower")
    for (row, column), value in np.ndenumerate(share):
        if value >= 0.01:
            ink = "#ffffff" if value > 0.5 else INK
            text = f"{value:.0%}"
            ax.text(column, row, text, ha="center", va="center", color=ink, fontsize=9)
    longest = len(counts)
    ax.set_xticks(range(longest), range(longest, 0, -1))
    ax.set_yticks(
        range(len(depths) + 1), ["hold", *(f"{d:g} MvB" for d in depths[::-1])]
    )
    ax.set(
        xlabel="Blocks left (each column adds up to 100%)",
        ylabel="Bump to the price this deep in the mempool",
    )
