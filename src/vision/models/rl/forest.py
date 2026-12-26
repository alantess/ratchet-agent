import json
from typing import NamedTuple

import torch
import xgboost as xgb

# Splits sit exactly on common input values, where float rounding would pick the branch
_NUDGE = 1e-5


class Forest(NamedTuple):
    """Gradient-boosted trees as tensors, so they can run inside compiled code.

    Every tree is a full binary tree in which node i has children 2i + 1 and 2i + 2.
    """

    feature: torch.Tensor  # [trees, nodes]
    threshold: torch.Tensor  # [trees, nodes] values below go left
    value: torch.Tensor  # [trees, nodes]
    bias: torch.Tensor  # []

    def margin(self, x: torch.Tensor) -> torch.Tensor:
        """Return the summed leaf values (log-odds) for each row of x."""
        trees, nodes = self.feature.shape
        tree = torch.arange(trees, device=x.device)
        node = torch.zeros(len(x), trees, dtype=torch.long, device=x.device)
        for _ in range((nodes + 1).bit_length() - 2):
            split = x.gather(1, self.feature[tree, node])
            node = 2 * node + 1 + (split >= self.threshold[tree, node])
        return self.value[tree, node].sum(dim=1) + self.bias


def forest_from_booster(
    booster: xgb.Booster, max_depth: int, device: torch.device
) -> Forest:
    """Convert a trained xgboost model into tensors."""
    dump = [json.loads(tree) for tree in booster.get_dump(dump_format="json")]
    shape = (len(dump), 2 ** (max_depth + 1) - 1)
    feature = torch.zeros(shape, dtype=torch.long)
    threshold = torch.full(shape, torch.inf)
    value = torch.zeros(shape)

    def fill(tree: int, i: int, node: dict) -> None:
        if i >= shape[1]:
            return
        if "leaf" in node:  # an early leaf fills everything below it
            value[tree, i] = node["leaf"]
            fill(tree, 2 * i + 1, node)
            fill(tree, 2 * i + 2, node)
            return
        children = {child["nodeid"]: child for child in node["children"]}
        feature[tree, i] = int(node["split"].removeprefix("f"))
        threshold[tree, i] = node["split_condition"]
        fill(tree, 2 * i + 1, children[node["yes"]])
        fill(tree, 2 * i + 2, children[node["no"]])

    for tree, root in enumerate(dump):
        fill(tree, 0, root)

    # The base score is whatever xgboost adds on top of the leaves
    forest = Forest(feature, threshold, value, torch.zeros(()))
    row = torch.zeros(1, booster.num_features())
    expected = booster.predict(xgb.DMatrix(row.numpy()), output_margin=True)
    bias = torch.tensor(expected[0]) - forest.margin(row)[0]
    forest = forest._replace(threshold=threshold - _NUDGE, bias=bias)
    return Forest(*(t.to(device) for t in forest))
