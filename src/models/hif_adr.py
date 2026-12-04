"""Typed case graph projections, two-layer HGT, and a fixed MLP label scorer."""

from typing import Any, Dict, Sequence, Tuple

import torch
from torch import nn

from src.graph.features import CaseFeatureEncoder

NODE_INPUT_DIMS = {
    "demographic": 4096,
    "drug": 4865,
    "regimen": 4097,
    "indication": 4096,
    "case": 6,
}


class NodeInputProjector(nn.Module):
    """Project inputs by node type and explicitly append the regimen presence mask."""

    def __init__(self, node_types: Sequence[str], hidden_dim: int):
        super().__init__()
        self.node_types = tuple(node_types)
        self.projectors = nn.ModuleDict()
        for node_type in self.node_types:
            if node_type == "case":
                self.projectors[node_type] = CaseFeatureEncoder(hidden_dim)
            else:
                self.projectors[node_type] = nn.Linear(NODE_INPUT_DIMS[node_type], hidden_dim)

    def forward(self, batch: Any) -> Dict[str, torch.Tensor]:
        result: Dict[str, torch.Tensor] = {}
        for node_type in self.node_types:
            x = batch[node_type].x
            if node_type == "regimen":
                mask = batch[node_type].present_mask.float().reshape(-1, 1)
                x = torch.cat([x.float(), mask], dim=1)
            result[node_type] = self.projectors[node_type](x.float())
        return result


class HGTEncoder(nn.Module):
    """Standard HGT case encoder with configurable layers and heads, residuals, and normalization."""

    def __init__(
        self,
        metadata: Tuple[Sequence[str], Sequence[Tuple[str, str, str]]],
        hidden_dim: int,
        dropout: float,
        layers: int = 2,
        heads: int = 4,
    ):
        super().__init__()
        if layers <= 0:
            raise ValueError("HGT layer count must be a positive integer")
        if heads <= 0 or hidden_dim % heads != 0:
            raise ValueError("HGT head count must be positive and divide hidden_dim evenly")
        try:
            from torch_geometric.nn import HGTConv
        except ImportError as error:
            raise ImportError("HGT training requires torch_geometric>=2.5") from error
        node_types, _ = metadata
        self.layer_count = layers
        self.head_count = heads
        self.projector = NodeInputProjector(node_types, hidden_dim)
        self.layers = nn.ModuleList(
            [HGTConv(hidden_dim, hidden_dim, metadata, heads=heads) for _ in range(layers)]
        )
        self.norms = nn.ModuleList(
            [
                nn.ModuleDict({node_type: nn.LayerNorm(hidden_dim) for node_type in node_types})
                for _ in range(layers)
            ]
        )
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.GELU()

    def forward(self, batch: Any) -> torch.Tensor:
        x_dict = self.projector(batch)
        for layer, norms in zip(self.layers, self.norms):
            # pyg-lib segment_matmul requires matching dtypes for inputs and relation weights.
            # Outer AMP may cover projection and label scoring, but run HGTConv in FP32.
            hgt_inputs = {key: value.float() for key, value in x_dict.items()}
            device_type = next(iter(hgt_inputs.values())).device.type
            with torch.autocast(device_type=device_type, enabled=False):
                updated = layer(hgt_inputs, batch.edge_index_dict)
            x_dict = {
                key: norms[key](value + self.dropout(self.activation(updated.get(key, value))))
                for key, value in x_dict.items()
            }
        return x_dict["case"]


class MLPClassifier(nn.Module):
    """Preserve parameter names for the existing case transform and linear classifier."""

    def __init__(self, dim, labels, dropout):
        super().__init__()
        self.case_tower = nn.Sequential(
            nn.Linear(dim, dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim, dim)
        )
        self.classifier = nn.Linear(dim, labels)
        nn.init.zeros_(self.classifier.bias)

    def forward(self, x):
        return self.classifier(self.case_tower(x.float()))


class HIFADR(nn.Module):
    def __init__(self, metadata, labels, config):
        super().__init__()
        self.encoder = HGTEncoder(
            metadata, config["hidden_dim"], config["dropout"], config["layers"], config["heads"]
        )
        self.scorer = MLPClassifier(config["hidden_dim"], labels, config["dropout"])

    def forward(self, batch):
        return self.scorer(self.encoder(batch))
