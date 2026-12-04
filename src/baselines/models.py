"""Medication-level MLP, set Transformer, relation-aware GAT, and RGCN."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.checkpoint import checkpoint

from src.models.hif_adr import NodeInputProjector

from .data import EDGE_TYPES, NODE_TYPES, case_layout, group_mean, homogeneous_inputs


def feedforward(input_dim: int, hidden_dim: int, layers: int, dropout: float):
    """Fixed-width feedforward network with nonlinearities between layers."""
    modules = []
    for index in range(layers):
        modules.append(nn.Linear(input_dim if index == 0 else hidden_dim, hidden_dim))
        if index < layers - 1:
            modules.extend((nn.GELU(), nn.Dropout(dropout)))
    return nn.Sequential(*modules)


class MedicationUnits(nn.Module):
    """Use fixed vector inputs to form nonlinear medication units with aligned context."""

    def __init__(self, hidden_dim: int, layers: int, dropout: float):
        super().__init__()
        self.projector = NodeInputProjector(NODE_TYPES, hidden_dim)
        self.fusion = feedforward(hidden_dim * 3 + 4, hidden_dim, layers, dropout)

    def forward(self, batch: Any):
        layout = case_layout(batch)
        features = self.projector(batch)
        edge = batch["drug", "indicated_for", "indication"].edge_index
        indications = group_mean(features["indication"][edge[1]], edge[0], features["drug"].size(0))
        roles = F.one_hot(layout.drug_role, num_classes=4).to(features["drug"].dtype)
        units = self.fusion(
            torch.cat((features["drug"], indications, features["regimen"][layout.drug_regimen], roles), dim=1)
        )
        return units, features["demographic"][layout.case_demo], features["case"], layout


class MLPEncoder(nn.Module):
    def __init__(self, hidden_dim: int, layers: int, dropout: float):
        super().__init__()
        self.units = MedicationUnits(hidden_dim, layers, dropout)
        self.fusion = feedforward(hidden_dim * 3, hidden_dim, layers, dropout)

    def forward(self, batch: Any):
        units, demo, cases, layout = self.units(batch)
        pooled = group_mean(units, layout.drug_case, layout.num_cases)
        return self.fusion(torch.cat((pooled, demo, cases), dim=1))


class TransformerCaseEncoder(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        layers: int,
        heads: int,
        dropout: float,
        feedforward_dim: int,
        attention_budget: int,
    ):
        super().__init__()
        self.units = MedicationUnits(hidden_dim, layers, dropout)
        self.type_embedding = nn.Embedding(3, hidden_dim)
        # Build each layer separately so TransformerEncoder does not copy identical initial weights.
        self.layers = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    hidden_dim, heads, feedforward_dim, dropout, activation="gelu", batch_first=True
                )
                for _ in range(layers)
            ]
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.attention_budget = attention_budget

    def encode_padded(self, tokens: torch.Tensor, padding: torch.Tensor):
        """Use bidirectional attention within each case without positional encoding or causal masks."""
        # Keep attention, residuals, and normalization in FP32 to avoid late-training FP16 overflow.
        with torch.autocast(device_type=tokens.device.type, enabled=False):
            tokens = tokens.float()
            for layer in self.layers:

                def apply_layer(values, mask, current=layer):
                    # Optimized backends may produce incorrect gradients for large QK scores; use the math backend.
                    # Keep this context inside the closure so checkpoint recomputation follows the same path.
                    with sdpa_kernel(SDPBackend.MATH):
                        return current(values, src_key_padding_mask=mask)

                if self.training and torch.is_grad_enabled():
                    tokens = checkpoint(apply_layer, tokens, padding, use_reentrant=False)
                else:
                    tokens = apply_layer(tokens, padding)
            return self.norm(tokens[:, 0])

    def forward(self, batch: Any):
        units, demo, cases, layout = self.units(batch)
        counts = torch.bincount(layout.drug_case, minlength=layout.num_cases)
        # Reorder units within the current microbatch only; preserve case output order.
        order = torch.argsort(layout.drug_case, stable=True)
        units = units[order]
        sizes = counts.detach().cpu().tolist()
        offsets = [0]
        for size in sizes:
            offsets.append(offsets[-1] + size)
        outputs = []
        start = 0
        while start < layout.num_cases:
            end, width = start, 2
            while end < layout.num_cases:
                next_width = max(width, sizes[end] + 2)
                if end > start and (end - start + 1) * next_width**2 > self.attention_budget:
                    break
                width = next_width
                end += 1
            tokens = units.new_zeros((end - start, width, units.size(1)))
            padding = torch.ones((end - start, width), dtype=torch.bool, device=units.device)
            tokens[:, 0] = cases[start:end] + self.type_embedding.weight[0]
            tokens[:, 1] = demo[start:end] + self.type_embedding.weight[1]
            padding[:, :2] = False
            group_counts = counts[start:end]
            total = offsets[end] - offsets[start]
            if total:
                rows = torch.repeat_interleave(torch.arange(end - start, device=units.device), group_counts)
                prefixes = group_counts.cumsum(0) - group_counts
                columns = (
                    torch.arange(total, device=units.device)
                    - torch.repeat_interleave(prefixes, group_counts)
                    + 2
                )
                # Type embeddings remain FP32 under AMP; indexed assignment must match the target sequence dtype.
                tokens[rows, columns] = (
                    units[offsets[start] : offsets[end]] + self.type_embedding.weight[2]
                ).to(tokens.dtype)
                padding[rows, columns] = False
            outputs.append(self.encode_padded(tokens, padding))
            start = end
        return torch.cat(outputs)


class GraphEncoder(nn.Module):
    def __init__(self, model: str, hidden_dim: int, layers: int, heads: int, dropout: float):
        super().__init__()
        from torch_geometric.nn import GATConv, RGCNConv

        self.model_name = model
        self.projector = NodeInputProjector(NODE_TYPES, hidden_dim)
        self.layers = nn.ModuleList()
        for _ in range(layers):
            if model == "gat":
                self.layers.append(
                    GATConv(
                        hidden_dim,
                        hidden_dim // heads,
                        heads=heads,
                        concat=True,
                        dropout=dropout,
                        add_self_loops=False,
                        edge_dim=len(EDGE_TYPES) + 1,
                    )
                )
            else:
                self.layers.append(
                    RGCNConv(
                        hidden_dim, hidden_dim, num_relations=len(EDGE_TYPES), aggr="mean", root_weight=True
                    )
                )
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(layers)])
        self.dropout = nn.Dropout(dropout)

    def forward(self, batch: Any):
        layout = case_layout(batch)
        features = self.projector(batch)
        x, edges, relations = homogeneous_inputs(batch, features)
        edge_features = None
        if self.model_name == "gat":
            nodes = torch.arange(x.size(0), device=x.device)
            edges = torch.cat((edges, torch.stack((nodes, nodes))), dim=1)
            relations = torch.cat((relations, relations.new_full((x.size(0),), len(EDGE_TYPES))))
            edge_features = F.one_hot(relations, num_classes=len(EDGE_TYPES) + 1).float()
        # Use float32 for graph aggregation, as in HGT, to stabilize sparse aggregation under mixed precision.
        with torch.autocast(device_type=x.device.type, enabled=False):
            x = x.float()
            for layer, norm in zip(self.layers, self.norms):
                update = layer(x, edges, edge_features if edge_features is not None else relations)
                x = norm(x + self.dropout(F.gelu(update)))
        return x[: layout.num_cases]


class BaselineModel(nn.Module):
    """Use a shared linear prediction interface for four baselines without an ADR text tower."""

    def __init__(self, encoder: nn.Module, hidden_dim: int, num_labels: int):
        super().__init__()
        self.encoder = encoder
        self.classifier = nn.Linear(hidden_dim, num_labels)
        self.num_labels = num_labels

    def forward(self, batch: Any):
        return self.classifier(self.encoder(batch))


def build_model(config, num_labels):
    if config.model == "mlp":
        encoder = MLPEncoder(config.hidden_dim, config.layers, config.dropout)
    elif config.model == "transformer":
        encoder = TransformerCaseEncoder(
            config.hidden_dim,
            config.layers,
            config.heads,
            config.dropout,
            config.feedforward_dim,
            config.transformer_attention_budget,
        )
    elif config.model in ("gat", "rgcn"):
        encoder = GraphEncoder(config.model, config.hidden_dim, config.layers, config.heads, config.dropout)
    else:
        raise ValueError("Statistical methods do not build neural networks")
    return BaselineModel(encoder, config.hidden_dim, num_labels)
