"""Retain PS records and their context without changing original indexes or shared vocabularies."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .constants import CASE_FEATURE_COLUMNS, ROLE_TO_ID


@dataclass(frozen=True)
class PSOnlySelection:
    """Keep original node positions, remapped relations, and filtered case statistics."""

    drug_indices: torch.Tensor
    indication_indices: torch.Tensor
    relation_source: torch.Tensor
    relation_target: torch.Tensor
    case_features: torch.Tensor
    relation_counts: torch.Tensor


def select_ps_context(
    role_ids: torch.Tensor,
    drug_cases: torch.Tensor,
    indication_cases: torch.Tensor,
    relation_source: torch.Tensor,
    relation_target: torch.Tensor,
    regimen_present: torch.Tensor,
    num_cases: int,
) -> PSOnlySelection:
    """Filter a case or disconnected batch while preserving the relative order of retained nodes."""

    drug_mask = role_ids == ROLE_TO_ID["PS"]
    drug_indices = torch.nonzero(drug_mask, as_tuple=False).flatten()
    edge_mask = drug_mask[relation_source]
    source = relation_source[edge_mask]
    target = relation_target[edge_mask]

    # Keep indications linked to at least one retained PS record; remove non-PS relation edges.
    indication_mask = torch.zeros(indication_cases.numel(), dtype=torch.bool)
    indication_mask[target] = True
    indication_indices = torch.nonzero(indication_mask, as_tuple=False).flatten()
    drug_map = torch.full((role_ids.numel(),), -1, dtype=torch.long)
    indication_map = torch.full((indication_cases.numel(),), -1, dtype=torch.long)
    drug_map[drug_indices] = torch.arange(drug_indices.numel())
    indication_map[indication_indices] = torch.arange(indication_indices.numel())

    features = torch.zeros((num_cases, len(CASE_FEATURE_COLUMNS)), dtype=torch.float32)
    features[:, CASE_FEATURE_COLUMNS.index("ps_count")] = torch.bincount(
        drug_cases[drug_indices], minlength=num_cases
    ).float()
    features[:, CASE_FEATURE_COLUMNS.index("regimen_present_count")] = torch.bincount(
        drug_cases[drug_indices[regimen_present[drug_indices]]], minlength=num_cases
    ).float()
    features[:, CASE_FEATURE_COLUMNS.index("indication_count")] = torch.bincount(
        indication_cases[indication_indices], minlength=num_cases
    ).float()
    return PSOnlySelection(
        drug_indices=drug_indices,
        indication_indices=indication_indices,
        relation_source=drug_map[source],
        relation_target=indication_map[target],
        case_features=features,
        relation_counts=torch.bincount(drug_cases[source], minlength=num_cases),
    )
