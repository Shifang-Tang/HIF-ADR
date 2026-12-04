from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Tuple

import torch
import torch.nn.functional as F


def distribution_balanced_repeat_rate(targets: torch.Tensor, class_frequencies: torch.Tensor) -> torch.Tensor:
    """Compute per-case DB Loss repeat rates from complete multi-hot labels."""

    if targets.ndim != 2 or targets.size(1) != class_frequencies.numel():
        raise ValueError("DB Loss target and class-frequency shapes differ")
    positive_rows, positive_labels = torch.nonzero(targets.bool(), as_tuple=True)
    if positive_rows.numel() == 0:
        raise ValueError("DB Loss batch has no positive labels")
    safe_frequency = class_frequencies.float().clamp(min=1.0)
    inverse_frequency = safe_frequency.reciprocal()
    repeat_rate = torch.zeros(targets.size(0), dtype=torch.float32, device=targets.device)
    repeat_rate.index_add_(0, positive_rows, inverse_frequency.index_select(0, positive_labels))
    return repeat_rate.clamp(min=1e-12).unsqueeze(1)


def distribution_balanced_loss_elements(
    logits: torch.Tensor,
    targets: torch.Tensor,
    class_frequencies: torch.Tensor,
    train_cases: int,
    repeat_rate: torch.Tensor,
    focal_gamma: float = 2.0,
    focal_balance: float = 2.0,
    map_alpha: float = 0.1,
    map_beta: float = 10.0,
    map_gamma: float = 0.2,
    negative_scale: float = 2.0,
    init_bias: float = 0.05,
) -> torch.Tensor:
    """Return elementwise DB-Focal loss with rebalancing and negative-tolerant regularization."""

    if logits.shape != targets.shape or logits.ndim != 2:
        raise ValueError("DB Loss logits and targets must be two-dimensional tensors of the same shape")
    if class_frequencies.ndim != 1 or class_frequencies.numel() != logits.size(1):
        raise ValueError("Class frequencies have an invalid shape for the current label block")
    if repeat_rate.shape != (logits.size(0), 1):
        raise ValueError("DB Loss repeat_rate shape mismatch")
    if train_cases <= 0 or negative_scale <= 0.0:
        raise ValueError("Invalid DB Loss training case count or negative_scale")

    logits = logits.float()
    targets = targets.to(dtype=logits.dtype)
    safe_frequency = class_frequencies.float().clamp(min=1.0)
    inverse_frequency = safe_frequency.reciprocal()
    prior_odds = (float(train_cases) / safe_frequency - 1.0).clamp(min=1e-12)
    initial_bias = -torch.log(prior_odds) * (init_bias / negative_scale)
    adjusted_logits = logits + initial_bias.unsqueeze(0)
    adjusted_logits = adjusted_logits * (targets + (1.0 - targets) * negative_scale)

    positive_weight = inverse_frequency.unsqueeze(0) / repeat_rate.float()
    weight = torch.sigmoid(map_beta * (positive_weight - map_gamma)) + map_alpha
    weight = weight * targets + weight * (1.0 - targets) / negative_scale
    cross_entropy = F.binary_cross_entropy_with_logits(adjusted_logits, targets, reduction="none")
    probability_true = torch.exp(-cross_entropy)
    return focal_balance * torch.pow(1.0 - probability_true, focal_gamma) * cross_entropy * weight


def _positive_layout(
    positive_rows: torch.Tensor, batch_size: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if positive_rows.ndim != 1 or positive_rows.numel() == 0:
        raise ValueError("Ranking loss requires at least one positive label")
    if bool(torch.any(positive_rows[1:] < positive_rows[:-1])):
        raise ValueError("Positive case indices must be sorted in ascending case order")
    counts = torch.bincount(positive_rows, minlength=batch_size)
    starts = counts.cumsum(0) - counts
    within = torch.arange(positive_rows.numel(), device=positive_rows.device)
    within = within - starts.index_select(0, positive_rows)
    return counts, starts, within


def _build_ideal_dcg_tables(ks: Sequence[int], device: torch.device) -> Tuple[torch.Tensor, ...]:
    """Compute IDCG deterministically on CPU and transfer it once to the ranking batch device."""

    return tuple(
        torch.log2(torch.arange(2, int(k) + 2, dtype=torch.float32)).reciprocal().cumsum(0).to(device=device)
        for k in ks
    )


def _multi_k_delta_ndcg(
    positive_ranks: torch.Tensor,
    negative_ranks: torch.Tensor,
    positive_counts: torch.Tensor,
    ks: Sequence[int],
    ideal_dcg_tables: Sequence[torch.Tensor],
) -> torch.Tensor:
    normalized_ks = tuple(int(k) for k in ks)
    tables = tuple(ideal_dcg_tables)
    if len(normalized_ks) != len(tables):
        raise ValueError("LambdaLoss K count differs from the number of IDCG tables")
    result = torch.zeros_like(negative_ranks, dtype=torch.float32)
    positive_ranks = positive_ranks.float()
    negative_ranks = negative_ranks.float()
    positive_counts = positive_counts.long()
    for k, ideal_discount in zip(normalized_ks, tables):
        if ideal_discount.numel() != k or ideal_discount.device != negative_ranks.device:
            raise ValueError("LambdaLoss IDCG table shape or device mismatch")
        positive_discount = torch.where(
            positive_ranks < k,
            torch.log2(positive_ranks + 2.0).reciprocal(),
            torch.zeros_like(positive_ranks),
        )
        negative_discount = torch.where(
            negative_ranks < k,
            torch.log2(negative_ranks + 2.0).reciprocal(),
            torch.zeros_like(negative_ranks),
        )
        ideal_length = positive_counts.clamp(min=1, max=k)
        idcg = ideal_discount.index_select(0, ideal_length - 1).unsqueeze(1)
        result = result + (positive_discount - negative_discount).abs() / idcg
    return result / float(len(normalized_ks))


@dataclass(frozen=True)
class PairwiseRankingContext:
    positive_rows: torch.Tensor
    positive_counts: torch.Tensor
    negative_counts: torch.Tensor
    positive_ranks: torch.Tensor
    negative_ranks: torch.Tensor
    lambda_normalizer: torch.Tensor
    valid_case_count: int
    lambda_valid_case_count: int
    ks: Tuple[int, ...]
    ideal_dcg_tables: Tuple[torch.Tensor, ...]


@torch.no_grad()
def build_pairwise_ranking_context(
    positive_scores: torch.Tensor,
    positive_rows: torch.Tensor,
    negative_scores: torch.Tensor,
    negative_valid: torch.Tensor,
    ks: Sequence[int],
) -> PairwiseRankingContext:
    """Prepare RankNet and Multi-K LambdaLoss normalization using frozen candidate-score ranks."""

    if negative_scores.shape != negative_valid.shape or negative_scores.ndim != 2:
        raise ValueError("Negative ranking scores and validity masks must be two-dimensional tensors of the same shape")
    if positive_scores.ndim != 1 or positive_scores.numel() != positive_rows.numel():
        raise ValueError("Positive ranking score and case-index shapes differ")
    normalized_ks = tuple(int(k) for k in ks)
    if not normalized_ks or min(normalized_ks) <= 0:
        raise ValueError("LambdaLoss K values must be a non-empty sequence of positive integers")

    batch_size = negative_scores.size(0)
    positive_counts, _, positive_within = _positive_layout(positive_rows, batch_size)
    negative_counts = negative_valid.sum(1).long()
    valid_cases = (positive_counts > 0) & (negative_counts > 0)
    valid_case_count = int(valid_cases.sum().item())
    if valid_case_count <= 0:
        raise ValueError("No cases are available for ranking loss")

    max_positive = int(positive_counts.max().item())
    positive_matrix = torch.full(
        (batch_size, max_positive),
        -torch.inf,
        dtype=torch.float32,
        device=negative_scores.device,
    )
    positive_valid = torch.zeros_like(positive_matrix, dtype=torch.bool)
    positive_matrix[positive_rows, positive_within] = positive_scores.detach().float()
    positive_valid[positive_rows, positive_within] = True
    negative_matrix = negative_scores.detach().float().masked_fill(~negative_valid.bool(), -torch.inf)
    candidate_scores = torch.cat([positive_matrix, negative_matrix], dim=1)
    candidate_valid = torch.cat([positive_valid, negative_valid.bool()], dim=1)
    order = torch.argsort(candidate_scores, dim=1, descending=True, stable=True)
    ranks = torch.empty_like(order)
    rank_values = torch.arange(order.size(1), device=order.device).expand_as(order)
    ranks.scatter_(1, order, rank_values)
    ranks = ranks.masked_fill(~candidate_valid, order.size(1))
    positive_ranks = ranks[:, :max_positive][positive_rows, positive_within]
    negative_ranks = ranks[:, max_positive:]

    pair_negative_ranks = negative_ranks.index_select(0, positive_rows)
    pair_valid = negative_valid.index_select(0, positive_rows).bool()
    pair_positive_counts = positive_counts.index_select(0, positive_rows)
    ideal_dcg_tables = _build_ideal_dcg_tables(normalized_ks, negative_scores.device)
    lambda_weight = _multi_k_delta_ndcg(
        positive_ranks.unsqueeze(1),
        pair_negative_ranks,
        pair_positive_counts,
        normalized_ks,
        ideal_dcg_tables,
    ).masked_fill(~pair_valid, 0.0)
    lambda_normalizer = torch.zeros(batch_size, dtype=torch.float32, device=negative_scores.device)
    lambda_normalizer.index_add_(0, positive_rows, lambda_weight.sum(1))
    lambda_valid_case_count = int((lambda_normalizer > 0).sum().item())
    return PairwiseRankingContext(
        positive_rows=positive_rows,
        positive_counts=positive_counts,
        negative_counts=negative_counts,
        positive_ranks=positive_ranks,
        negative_ranks=negative_ranks,
        lambda_normalizer=lambda_normalizer,
        valid_case_count=valid_case_count,
        lambda_valid_case_count=lambda_valid_case_count,
        ks=normalized_ks,
        ideal_dcg_tables=ideal_dcg_tables,
    )


def pairwise_ranking_loss_chunk(
    positive_scores: torch.Tensor,
    negative_scores: torch.Tensor,
    negative_valid: torch.Tensor,
    negative_ranks: torch.Tensor,
    context: PairwiseRankingContext,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute a negative block's normalized contribution to full RankNet and LambdaLoss."""

    if negative_scores.shape != negative_valid.shape:
        raise ValueError("Negative ranking score and validity-mask shapes differ")
    if negative_scores.shape != negative_ranks.shape:
        raise ValueError("Negative ranking score and frozen-rank shapes differ")
    rows = context.positive_rows
    pair_valid = negative_valid.index_select(0, rows).bool()
    pair_logits = negative_scores.float().index_select(0, rows)
    pair_logits = pair_logits - positive_scores.float().unsqueeze(1)
    pair_loss = F.softplus(pair_logits)

    ranknet_denominator = (
        (context.positive_counts.index_select(0, rows) * context.negative_counts.index_select(0, rows))
        .float()
        .clamp(min=1.0)
    )
    ranknet = (
        pair_loss * pair_valid.float() / ranknet_denominator.unsqueeze(1) / float(context.valid_case_count)
    ).sum()

    if context.lambda_valid_case_count <= 0:
        lambda_loss = pair_loss.sum() * 0.0
    else:
        delta = _multi_k_delta_ndcg(
            context.positive_ranks.unsqueeze(1),
            negative_ranks.index_select(0, rows),
            context.positive_counts.index_select(0, rows),
            context.ks,
            context.ideal_dcg_tables,
        ).masked_fill(~pair_valid, 0.0)
        lambda_denominator = context.lambda_normalizer.index_select(0, rows)
        valid_lambda = lambda_denominator > 0
        lambda_loss = (
            pair_loss
            * delta
            * valid_lambda.unsqueeze(1).float()
            / lambda_denominator.clamp(min=1e-12).unsqueeze(1)
            / float(context.lambda_valid_case_count)
        ).sum()
    if not bool(torch.isfinite(ranknet)) or not bool(torch.isfinite(lambda_loss)):
        raise FloatingPointError("Ranking loss is non-finite")
    return ranknet, lambda_loss
