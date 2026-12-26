from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import polars as pl
import torch
from satspuddle.utils.storage import Table, load_range, load_table

from vision.models.rl.config import PROJECT, EnvConfig


class Tape(NamedTuple):
    """Recorded market as fixed-shape tensors: T ticks, B fee-rate bins, K blocks."""

    mempool: torch.Tensor  # [T, B] vB waiting
    flow: torch.Tensor  # [T, B] vB that arrived minus dropped since the first tick
    edges: torch.Tensor  # [B + 1] fee-rate bin edges
    start_rates: torch.Tensor  # [T, P] fee rates of recent real arrivals
    baseline: torch.Tensor  # [T] usual fee rate to get into the next block lately
    next_block: torch.Tensor  # [T] index of the first block after each tick
    block_time: torch.Tensor  # [K] seconds since the first tick
    block_cutoff: torch.Tensor  # [K] lowest fee rate that got in
    starts: torch.Tensor  # [T] ticks where an episode may start, padded
    n_starts: torch.Tensor  # [] number of valid entries in starts
    rooms: torch.Tensor  # [K] vB that recorded blocks had room for, padded
    n_rooms: torch.Tensor  # [] number of valid entries in rooms


@dataclass(frozen=True)
class Recording:
    """The recorded market and the ticks where episodes may start."""

    tape: Tape  # without starts and rooms
    usable: np.ndarray  # [T] whether an episode fits, clear of outages
    rooms: np.ndarray  # [K] vB each block had room for, 0 if unknown
    block_tick: np.ndarray  # [K] last tick before each block
    split: int  # tick where the held-out part begins
    margin: int  # ticks kept free before a boundary
    first_time: int
    last_time: int
    first_height: int
    last_height: int

    def section(self, first: int, last: int) -> Tape | None:
        """Return the tape with episodes starting in ticks [first, last), if any fit."""
        starts = np.flatnonzero(self.usable[: max(last, 0)])
        starts = starts[starts >= first]
        if len(starts) == 0:
            return None
        inside = (self.block_tick >= first) & (self.block_tick < last)
        rooms = self.rooms[inside & (self.rooms > 0)]

        def padded(values: np.ndarray, size: int) -> torch.Tensor:
            values = np.pad(values, (0, size - len(values))).astype(np.int64)
            return torch.tensor(values, device=self.tape.edges.device)

        return self.tape._replace(
            starts=padded(starts, len(self.usable)),
            n_starts=self.tape.next_block.new_tensor(len(starts)),
            rooms=padded(rooms, len(self.rooms)),
            n_rooms=self.tape.next_block.new_tensor(len(rooms)),
        )

    def splits(self) -> tuple[Tape, Tape]:
        """Return the training part and the held-out part after it."""
        train = self.section(0, self.split - self.margin)
        held_out = self.section(self.split, len(self.usable) - self.margin)
        if train is None or held_out is None:
            raise ValueError("Not enough data for a held-out part: collect more.")
        return train, held_out


def block_cutoffs(txs: pl.DataFrame, tail_vb: int) -> np.ndarray:
    """Return each block's cutoff: the package fee rate tail_vb before its end.

    Blocks list packages from best to worst paying, so a group that pays more than the
    one before it must belong to the same package.
    """
    cutoffs = []
    for _, block in txs.group_by("height", maintain_order=True):
        fees: list[float] = []
        sizes: list[float] = []
        for fee, weight in block.select("fee", "weight").iter_rows():
            size = weight / 4
            while fees and fee * sizes[-1] > fees[-1] * size * (1 + 1e-12):
                fee += fees.pop()
                size += sizes.pop()
            fees.append(fee)
            sizes.append(size)
        filled = np.cumsum(sizes)
        last = np.searchsorted(filled, filled[-1] - tail_vb)
        cutoffs.append(fees[last] / sizes[last])
    return np.array(cutoffs)


def baseline_rates(
    mempool: np.ndarray, edges: np.ndarray, config: EnvConfig
) -> np.ndarray:
    """Return the median next-block price over the time leading up to each tick.

    The price at one moment would not do: it collapses for a minute after every block.
    """
    episode = config.episode
    from_top = mempool[:, ::-1].cumsum(axis=1)
    index = (from_top < episode.baseline_depth_mvb * 1e6).sum(axis=1)
    bins = mempool.shape[1]
    price = pl.Series(edges[bins - index.clip(max=bins - 1)])
    window = episode.baseline_window_s // config.tape.tick_s
    return price.rolling_median(window, min_samples=1).to_numpy()


def block_rooms(
    mempool: np.ndarray, cutoffs: np.ndarray, edges: np.ndarray, capacity: int
) -> np.ndarray:
    """Return how much of the best-paying vB in the mempool made it into each block.

    Args:
        mempool: [K, B] vB waiting just before each block.
        cutoffs: [K] lowest fee rate that got in.
        edges: [B + 1] fee-rate bin edges.
        capacity: Most vB a block can hold.
    """
    bins = len(edges) - 1
    bin_ = (np.digitize(cutoffs, edges) - 1).clip(0, bins - 1)
    row = np.arange(len(cutoffs))
    better = mempool.sum(axis=1) - mempool.cumsum(axis=1)[row, bin_]
    part = np.log(edges[bin_ + 1] / cutoffs) / np.log(edges[1] / edges[0])
    room = better + mempool[row, bin_] * part.clip(0, 1)
    return np.rint(room.clip(max=capacity)).astype(np.int64)


def load_recording(config: EnvConfig, device: torch.device) -> Recording:
    """Rebuild the mempool over time from the collected tables."""
    data, tape = config.data, config.tape
    root = PROJECT / data.root
    snapshots = load_table(root, Table.MEMPOOL)
    if data.last_height is not None:
        snapshots = snapshots.filter(pl.col("height") <= data.last_height + 1)
    taken = (
        snapshots.select(pl.col("time").unique().sort()).collect()["time"].to_numpy()
    )
    end_time = taken[-1]

    blocks = (
        load_range(root, Table.MEMPOOL_STATS, data.first_height, data.last_height)
        .select("height", "time")
        .filter(pl.col("time") <= end_time)
        .collect()
        .tail(data.window_blocks)
    )
    heights, block_time = blocks["height"].to_numpy(), blocks["time"].to_numpy()
    block_txs = load_range(root, Table.TX_FEES, int(heights[0]), int(heights[-1]))
    block_txs = block_txs.filter(pl.col("height").is_in(heights.tolist())).collect()
    full = np.isin(heights, block_txs["height"])  # an empty block counts as missed
    heights, block_time = heights[full], block_time[full]
    holes = np.flatnonzero(np.diff(heights) != 1)  # blocks were missed after these
    # The snapshot before the first block gives the package rates known at that point
    first = max(np.searchsorted(taken, block_time[0], side="right") - 1, 0)
    snapshots = snapshots.filter(pl.col("time") >= taken[first]).collect()
    cutoffs = block_cutoffs(block_txs, data.cutoff_tail_vb)
    ticks = np.arange(block_time[0] + 3, end_time, tape.tick_s)

    # Every transaction seen, with those still waiting never leaving. What left unseen in a
    # missed block was gone by the next tracked block or snapshot
    exits = (
        load_range(root, Table.MEMPOOL_TXS, int(heights[0]))
        .filter(pl.col("exit_time") <= end_time)
        .collect()
        .unique("txid", keep="last")
    )
    left = snapshots.join(exits, on="txid", how="anti").sort("time")
    left = left.unique("txid", keep="last")
    gone = np.unique(np.r_[taken, block_time[holes + 1], end_time + 1])
    gone = gone[np.searchsorted(gone, left["time"].to_numpy(), side="right")]
    left = left.with_columns(mined=pl.col("time") < end_time, exit_time=pl.Series(gone))
    txs = (
        pl.concat([exits, left], how="diagonal")
        .sort("entry_time", "txid")
        .with_row_index("tx")
    )

    edges = np.geomspace(tape.rate_min, tape.rate_max, tape.rate_bins + 1)
    flow, mined = _flows(txs, snapshots, ticks, edges)
    mempool = flow - mined

    # Fee rates of the real transactions that arrived shortly before each tick
    entry = txs["entry_time"].to_numpy()
    rates = (txs["fee"] * 4 / txs["weight"]).to_numpy()
    low = np.searchsorted(entry, ticks - tape.start_window_s)
    high = np.searchsorted(entry, ticks, side="right")
    picks = np.random.default_rng(0).random((len(ticks), tape.start_pool))
    picks = low[:, None] + (picks * (high - low)[:, None]).astype(int)
    start_rates = rates[picks.clip(max=len(rates) - 1)].clip(tape.rate_min)

    # Ticks where an episode fits without touching a split boundary or an outage
    next_block = np.searchsorted(block_time, ticks, side="right")
    margin = int(data.margin_h * 3600 / tape.tick_s)
    longest = max(config.episode.deadlines)
    clear = np.ones(len(ticks), dtype=bool)
    arrivals = np.append(entry[entry >= block_time[0]], end_time)
    for i in np.flatnonzero(np.diff(arrivals) > data.max_quiet_s):
        # Drop every block interval that the outage touches
        before = np.searchsorted(block_time, arrivals[i], side="right") - 1
        after = np.searchsorted(block_time, arrivals[i + 1])
        begin = np.searchsorted(ticks, block_time[before]) - margin
        end = np.searchsorted(ticks, [*block_time, end_time][after])
        clear[max(begin, 0) : end + 1] = False
    usable = clear & (next_block + longest < len(heights))
    for i in holes:
        # Before a missed block, transactions that no snapshot saw are absent
        snapshot = taken[np.searchsorted(taken, block_time[i], side="right") - 1]
        begin = np.searchsorted(ticks, snapshot) - margin
        # After it, the usual fee looks back over the outage for a while
        end = np.searchsorted(
            ticks, block_time[i + 1] + config.episode.baseline_window_s
        )
        clear[max(begin, 0) : end + 1] = False
        usable &= clear & ((next_block > i) | (next_block + longest <= i + 1))

    # Known only with a tick since the previous block and no outage
    block_tick = np.searchsorted(ticks, block_time) - 1
    known = (np.diff(block_tick, prepend=-1) > 0) & (block_tick >= 0)
    known &= clear[block_tick] & (cutoffs > config.blocks.contested_rate)
    rooms = block_rooms(mempool[block_tick], cutoffs, edges, config.blocks.capacity_vb)

    def tensor(values: np.ndarray, dtype: torch.dtype) -> torch.Tensor:
        return torch.tensor(values, dtype=dtype, device=device)

    shared = Tape(
        mempool=tensor(mempool, torch.long),
        flow=tensor(flow, torch.long),
        edges=tensor(edges, torch.float32),
        start_rates=tensor(start_rates, torch.float32),
        baseline=tensor(baseline_rates(mempool, edges, config), torch.float32),
        next_block=tensor(next_block, torch.long),
        block_time=tensor(block_time - ticks[0], torch.long),
        block_cutoff=tensor(cutoffs, torch.float32),
        starts=torch.empty(0),
        n_starts=torch.empty(0),
        rooms=torch.empty(0),
        n_rooms=torch.empty(0),
    )
    return Recording(
        tape=shared,
        usable=usable,
        rooms=np.where(known, rooms, 0),
        block_tick=block_tick,
        split=int(data.train_share * len(ticks)),
        margin=margin,
        first_time=int(ticks[0]),
        last_time=int(end_time),
        first_height=int(heights[0]),
        last_height=int(heights[-1]),
    )


def _flows(
    txs: pl.DataFrame, snapshots: pl.DataFrame, ticks: np.ndarray, edges: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return [T, B] cumulative vB: net arrivals, and transactions mined.

    A transaction enters at its own fee rate and moves to its package's rate at the
    next snapshot, which is when that rate was really known.
    """
    shape = (len(ticks) + 1, len(edges) - 1)
    size = np.rint(txs["weight"].to_numpy() / 4)

    def bins(frame: pl.DataFrame, fee: str, weight: str) -> np.ndarray:
        rate = (frame[fee] * 4 / frame[weight]).to_numpy() * (1 + 1e-9)
        return (np.digitize(rate, edges) - 1).clip(0, shape[1] - 1)

    def cumulative(time: np.ndarray, bin_: np.ndarray, vb: np.ndarray) -> np.ndarray:
        """Sum vB over all events up to and including each tick."""
        cell = np.searchsorted(ticks, time) * shape[1] + bin_
        total = np.bincount(cell, weights=vb, minlength=shape[0] * shape[1])
        return np.rint(total.reshape(shape).cumsum(axis=0)[:-1]).astype(np.int64)

    # One row per known rate: at entry, then at each snapshot
    seen = snapshots.join(txs.select("txid", "tx", "exit_time"), on="txid")
    seen = seen.filter(pl.col("time") < pl.col("exit_time"))
    tx = np.concatenate([txs["tx"].to_numpy(), seen["tx"].to_numpy()])
    time = np.concatenate([txs["entry_time"].to_numpy(), seen["time"].to_numpy()])
    bin_ = np.concatenate(
        [bins(txs, "fee", "weight"), bins(seen, "chunk_fee", "chunk_weight")]
    )
    order = np.lexsort((np.arange(len(tx)), time, tx))
    tx, time, bin_ = tx[order], time[order], bin_[order]
    first = np.r_[True, tx[1:] != tx[:-1]]
    moved = ~first & (bin_ != np.r_[0, bin_[:-1]])
    enter = first | moved
    before = np.flatnonzero(moved) - 1
    last_bin = bin_[np.r_[first[1:], True]]

    exit_time = txs["exit_time"].to_numpy()
    is_mined = txs["mined"].to_numpy()
    dropped = ~is_mined
    flow = (
        cumulative(time[enter], bin_[enter], size[tx[enter]])
        - cumulative(time[moved], bin_[before], size[tx[moved]])
        - cumulative(exit_time[dropped], last_bin[dropped], size[dropped])
    )
    mined = cumulative(exit_time[is_mined], last_bin[is_mined], size[is_mined])
    return flow, mined
