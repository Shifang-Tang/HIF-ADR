"""Reuse original vectors and compact indexes to recover case and medication membership."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

import torch

from src.graph.constants import ROLES, case_edge_types

NODE_TYPES = ("case", "demographic", "drug", "regimen", "indication")
EDGE_TYPES = case_edge_types()


@dataclass
class CaseLayout:
    num_cases: int
    drug_case: torch.Tensor
    drug_role: torch.Tensor
    drug_regimen: torch.Tensor
    case_demo: torch.Tensor
    owners: Dict[str, torch.Tensor]


def case_layout(batch: Any) -> CaseLayout:
    """Support annual components and PyG batches without relying on node.batch or n_id numbering."""
    sizes = {name: batch[name].x.size(0) for name in NODE_TYPES}
    device = batch["case"].x.device
    owners = {
        name: torch.full((count,), -1, device=device, dtype=torch.long) for name, count in sizes.items()
    }
    owners["case"] = torch.arange(sizes["case"], device=device)

    def assign(name: str, indices: torch.Tensor, values: torch.Tensor) -> None:
        if indices.numel() != torch.unique(indices).numel():
            raise ValueError("%s node membership is duplicated" % name)
        if indices.numel() and bool((owners[name][indices] >= 0).any()):
            raise ValueError("%s nodes belong to multiple cases" % name)
        owners[name][indices] = values

    demo_edge = batch["case", "has_demo", "demographic"].edge_index
    if demo_edge.size(1) != sizes["case"] or torch.unique(demo_edge[0]).numel() != sizes["case"]:
        raise ValueError("Each case must have exactly one demographic node")
    assign("demographic", demo_edge[1], demo_edge[0])
    demo_for_case = torch.empty(sizes["case"], device=device, dtype=torch.long)
    demo_for_case[demo_edge[0]] = demo_edge[1]
    regimen_role = torch.full((sizes["regimen"],), -1, device=device, dtype=torch.long)
    for role_id, role in enumerate(ROLES):
        edge = batch["case", "has_regimen_" + role, "regimen"].edge_index
        assign("regimen", edge[1], edge[0])
        regimen_role[edge[1]] = role_id
    drug_edge = batch["drug", "administered_as", "regimen"].edge_index
    if drug_edge.size(1) != sizes["drug"] or torch.unique(drug_edge[1]).numel() != sizes["regimen"]:
        raise ValueError("Each medication record must correspond to exactly one regimen node, including missing regimens")
    assign("drug", drug_edge[0], owners["regimen"][drug_edge[1]])
    regimen_for_drug = torch.empty(sizes["drug"], device=device, dtype=torch.long)
    regimen_for_drug[drug_edge[0]] = drug_edge[1]
    indication_edge = batch["case", "has_indi", "indication"].edge_index
    assign("indication", indication_edge[1], indication_edge[0])
    for name in NODE_TYPES:
        if bool((owners[name] < 0).any()) or bool((owners[name] >= sizes["case"]).any()):
            raise ValueError("%s nodes have no valid case membership" % name)
    for source, relation, target in EDGE_TYPES:
        edge = batch[source, relation, target].edge_index
        if edge.numel() and not torch.equal(owners[source][edge[0]], owners[target][edge[1]]):
            raise ValueError("Cross-case edge detected: %s" % relation)
    return CaseLayout(
        sizes["case"], owners["drug"], regimen_role[regimen_for_drug], regimen_for_drug, demo_for_case, owners
    )


def group_mean(x: torch.Tensor, groups: torch.Tensor, count: int) -> torch.Tensor:
    """Mean-pool by membership using FP32 accumulation for low-precision inputs; return zeros for empty groups."""
    # Under AMP, a finite mean may have an overflowing FP16 sum; counts also need sufficient precision.
    values = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
    result = values.new_zeros((count, values.size(-1)))
    denominators = values.new_zeros((count, 1))
    if x.size(0):
        result.index_add_(0, groups, values)
        denominators.index_add_(0, groups, values.new_ones((values.size(0), 1)))
    return result / denominators.clamp_min(1)


def homogeneous_inputs(batch: Any, features: Dict[str, torch.Tensor]):
    """Preserve directed relation IDs and all original edges without merging same-name drug nodes."""
    offsets, parts, cursor = {}, [], 0
    for name in NODE_TYPES:
        offsets[name] = cursor
        parts.append(features[name])
        cursor += features[name].size(0)
    edges, relations = [], []
    for relation_id, (source, relation, target) in enumerate(EDGE_TYPES):
        original = batch[source, relation, target].edge_index
        shifted = original + original.new_tensor([[offsets[source]], [offsets[target]]])
        edges.append(shifted)
        relations.append(original.new_full((original.size(1),), relation_id))
    return torch.cat(parts), torch.cat(edges, dim=1), torch.cat(relations)
