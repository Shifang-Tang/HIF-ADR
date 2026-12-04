from __future__ import annotations

import torch
from torch import nn


class CaseFeatureEncoder(nn.Module):
    """Project six case-level structural features into the HGT hidden space."""

    input_dim = 6

    def __init__(self, hidden_dim: int):
        super().__init__()
        if hidden_dim < 1:
            raise ValueError("hidden_dim must be positive")
        self.encoder = nn.Sequential(
            nn.Linear(self.input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        linear = self.encoder[0]
        nn.init.xavier_uniform_(linear.weight)
        nn.init.zeros_(linear.bias)

    def forward(self, case_features: torch.Tensor) -> torch.Tensor:
        if case_features.ndim != 2 or case_features.size(-1) != self.input_dim:
            raise ValueError("Case structural features must be an [N, 6] tensor")
        if bool((case_features < 0).any()):
            raise ValueError("Case structural features must not contain negative values")
        return self.encoder(torch.log1p(case_features.float()))
