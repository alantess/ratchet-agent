from pathlib import Path
from typing import Self

import polars as pl
import torch
import xgboost as xgb
from rich.console import Console
from rich.table import Table as RichTable
from satspuddle.utils.storage import Table, load_range, load_table
from torch.nn.functional import logsigmoid

# Temporary will change later
_PATH = Path(__file__).resolve().parents[3] / "data"


def grab_data(root: Path = _PATH) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load mempool transactions as survival data, oldest first.

    The event is being mined; removed and still waiting transactions are censored.

    Args:
        root: Folder holding the satspuddle tables.

    Returns:
        x: (N, 2) fee rate in sat/vB and vsize.
        t: (N,) blocks waited.
        e: (N,) event indicator (1 = mined, 0 = censored).
    """
    # Stop at the newest snapshot: transactions still waiting later are not recorded
    waiting = (
        load_table(root, Table.MEMPOOL)
        .filter(pl.col("time") == pl.col("time").max())
        .with_columns(mined=False)
        .collect()
    )
    exits = (
        load_range(root, Table.MEMPOOL_TXS)
        .filter(pl.col("exit_time") <= waiting["time"][0])
        .collect()
    )

    # Censored transactions left before block `height`, so they waited one block less
    blocks = (
        pl.col("height") - pl.col("entry_height") - pl.col("mined").not_().cast(int)
    )
    txs = (
        pl.concat([exits, waiting], how="diagonal")
        .with_columns(feerate=pl.col("fee") / pl.col("vsize"), blocks=blocks)
        .filter(pl.col("blocks") >= 1)
        .sort("entry_time")
    )
    x = txs.select("feerate", "vsize").to_torch(dtype=pl.Float32)
    return x, txs["blocks"].to_torch(), txs["mined"].to_torch()


def expand(
    x: torch.Tensor, t: torch.Tensor, e: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Expand survival data to person-period format, one row per subject per interval at risk.

    Args:
        x: (N, D) feature matrix.
        t: (N,) last observed interval per subject, as integers >= 1.
        e: (N,) event indicator (1 = event, 0 = censored).

    Returns:
        z: (t.sum(), D + 1) features with the interval index as the last column.
        y: (t.sum(),) labels, 1 only on the final row of subjects with an event.
        ids: (t.sum(),) source row in x for each expanded row.
    """
    t = t.long()
    if (t < 1).any():
        raise ValueError("All durations t must be at least 1.")

    # Source row for each expanded row
    ids = torch.repeat_interleave(t)

    # Interval index within each subject: 1, ..., t[i]
    ends = t.cumsum(dim=0)
    starts = ends - t
    k = torch.arange(len(ids), device=t.device) - starts[ids] + 1

    # Events occur only on each subject's final row
    y = torch.zeros(len(ids), device=t.device)
    y[ends - 1] = e.to(y.dtype)

    z = torch.cat([x[ids], k.unsqueeze(1)], dim=1)
    return z, y, ids


class DiscreteSurvivalGBT:
    """XGBoost model for discrete-time survival analysis.

    Models the hazard P(T = k | T >= k, x) with a logistic loss on person-period data.

    Args:
        n_trees: Number of boosting rounds.
        lr: Learning rate applied to each tree.
        max_depth: Maximum depth of each tree.
        lam: L2 penalty on leaf values.
        gamma: Minimum gain required to split.
        min_child_weight: Minimum Hessian sum in each child.
    """

    def __init__(
        self,
        n_trees: int,
        lr: float = 0.05,
        max_depth: int = 4,
        lam: float = 1.0,
        gamma: float = 0.0,
        min_child_weight: float = 1.0,
    ) -> None:
        self.n_trees = n_trees
        self.lr = lr
        self.max_depth = max_depth
        self.lam = lam
        self.gamma = gamma
        self.min_child_weight = min_child_weight
        self.booster: xgb.Booster | None = None

    @torch.no_grad()
    def fit(self, x: torch.Tensor, t: torch.Tensor, e: torch.Tensor) -> Self:
        """Fit to features x, last observed intervals t and event indicators e."""
        z, y, _ = expand(x, t, e)
        params = {
            "objective": "binary:logistic",
            "device": str(z.device),
            "learning_rate": self.lr,
            "max_depth": self.max_depth,
            "reg_lambda": self.lam,
            "gamma": self.gamma,
            "min_child_weight": self.min_child_weight,
        }
        data = xgb.QuantileDMatrix(z.cpu().numpy(), y.cpu().numpy())
        self.booster = xgb.train(params, data, num_boost_round=self.n_trees)
        return self

    @torch.no_grad()
    def hazard(self, x: torch.Tensor, k: int) -> torch.Tensor:
        """Return (N, k) hazards P(T = j | T >= j, x) for j = 1, ..., k."""
        return torch.sigmoid(self._predict_logits(x, k))

    @torch.no_grad()
    def survival(self, x: torch.Tensor, k: int) -> torch.Tensor:
        """Return (N, k) survival probabilities P(T > j | x) for j = 1, ..., k."""
        return logsigmoid(-self._predict_logits(x, k)).cumsum(dim=1).exp()

    def _predict_logits(self, x: torch.Tensor, k: int) -> torch.Tensor:
        """Return (N, k) hazard logits for intervals 1, ..., k."""
        if self.booster is None:
            raise RuntimeError("Call fit before predicting.")

        n = len(x)
        intervals = torch.arange(1, k + 1, dtype=x.dtype, device=x.device).repeat(n)
        z = torch.cat([x.repeat_interleave(k, dim=0), intervals.unsqueeze(1)], dim=1)

        data = xgb.DMatrix(z.cpu().numpy())
        logits = self.booster.predict(data, output_margin=True)
        return torch.from_numpy(logits).to(x.device).view(n, k)


def main() -> None:
    """Train on the oldest 80% of transactions and check predictions on the rest."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x, t, e = (data.to(device) for data in grab_data())
    split = int(0.8 * len(x))
    x_test, t_test, e_test = x[split:], t[split:], e[split:]

    model = DiscreteSurvivalGBT(n_trees=200, lr=0.1)
    model.fit(x[:split], t[:split], e[:split])
    predicted = 1 - model.survival(x_test, k=12).mean(dim=0)

    # Kaplan-Meier estimate, which accounts for censoring
    z, y, _ = expand(x_test, t_test, e_test)
    hazard = torch.stack([y[z[:, -1] == k].mean() for k in range(1, 13)])
    actual = 1 - (1 - hazard).cumprod(dim=0)

    table = RichTable(
        title="Discrete Survival GBT",
        caption=f"{split:,} train / {len(x_test):,} test",
    )
    table.add_column("Mined within", justify="right", style="cyan", no_wrap=True)
    table.add_column("Predicted", justify="right", style="magenta")
    table.add_column("Actual", justify="right", style="green")
    for k in (1, 3, 6, 12):
        blocks = f"{k} block" if k == 1 else f"{k} blocks"
        table.add_row(blocks, f"{predicted[k - 1]:.1%}", f"{actual[k - 1]:.1%}")
    Console().print(table)


if __name__ == "__main__":
    main()
