"""Accumulate equally weighted case-level Top-K metrics using complete ground truth."""

import torch

KS = (1, 5, 10, 20)


def ranking_sums(ranked, truth, mapping, ks=KS):
    """Map model output IDs to cohort truth IDs; use -1 for absent labels."""
    if truth.ndim != 2 or ranked.size(0) != truth.size(0) or not truth.any(1).all():
        raise ValueError("Every evaluation case requires complete, non-empty reported labels")
    local = mapping[ranked]
    hits = truth.gather(1, local.clamp_min(0)) & (local >= 0)
    totals = truth.sum(1)
    result = {}
    discounts = torch.arange(2, max(ks) + 2, device=ranked.device, dtype=torch.float64).log2().reciprocal()
    ideal = discounts.cumsum(0)
    for k in ks:
        present = hits[:, :k]
        dcg = (present * discounts[: present.size(1)]).sum(1)
        result[f"ndcg@{k}"] = (dcg / ideal[totals.clamp_max(k) - 1]).sum().item()
        result[f"recall@{k}"] = (present.sum(1) / totals.double()).sum().item()
        ranks = torch.arange(1, present.size(1) + 1, device=ranked.device, dtype=torch.float64)
        precision = present.cumsum(1) / ranks
        result[f"map@{k}"] = ((precision * present).sum(1) / totals).sum().item()
        result[f"hit@{k}"] = present.any(1).sum().item()
    return result
