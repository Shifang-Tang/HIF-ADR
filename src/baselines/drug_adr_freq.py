"""Drug-ADR-Freq: predict reported ADRs from active ingredients of primary suspect drugs."""

from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock

from src.baselines.ingredient_counts import (
    Frequencies, Vocabulary, case_blocks, checked_drug_vocab, read_aliases,
)
from src.encoding.common import sha256_file
from src.metrics import KS, ranking_sums
from src.settings import cohort_parser, data_settings, dataset_paths, digest, write_json
from src.training.data import Cohort
from src.training.engine import save_checkpoint


MODEL_NAME = "drug_adr_freq"
STATS_FILE = "frequency_statistics.npz"


class Scorer:
    def __init__(self, stats):
        self.stats = stats
        self.k = min(max(KS), len(stats.global_counts))

    def scores(self, known):
        """Return historical PT IDs with positive scores and report frequencies; weight known ingredients equally."""
        if len(known) == 1:
            row = self.stats.pairs.getrow(known[0])
            return row.indices, row.data / self.stats.support[known[0]]
        if known:
            ids = list(known)
            rates = self.stats.pairs[ids].multiply((1.0 / self.stats.support[ids])[:, None])
            scores = np.asarray(rates.sum(axis=0)).ravel() / len(ids)
        else:
            scores = self.stats.global_counts / self.stats.cases
        labels = np.flatnonzero(scores)
        return labels, scores[labels]

    def rank(self, known):
        labels, scores = self.scores(known)
        ranked = labels[np.lexsort((labels, -scores))[: self.k]]
        if len(ranked) < self.k:
            zeros = np.setdiff1d(np.arange(self.k), ranked)
            ranked = np.concatenate((ranked, zeros[: self.k - len(ranked)]))
        return ranked.astype(np.int64, copy=False)


def fit_checkpoint(directory, cohort, vocab_path, aliases):
    """Reuse frozen results for the same split and ingredient mapping; publish the checkpoint after the counts."""
    checkpoint = directory / "model.pt"
    identity = {
        "model": MODEL_NAME,
        "data_identity": cohort.identity,
        "labels": cohort.labels,
        "train_cases": len(cohort.rows["train"]),
        "alias_digest": digest(aliases),
    }
    if checkpoint.exists():
        record = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if any(record.get(key) != value for key, value in identity.items()):
            raise ValueError("The existing baseline differs in method, historical split, vocabulary, or ingredient mapping; choose a new output directory")
        return record

    vocab, definitions = Vocabulary.read(vocab_path, aliases)
    stats = Frequencies.fit(cohort, vocab)
    table = directory / STATS_FILE
    pending = table.with_suffix(".npz.tmp")
    try:
        stats.save(pending)
        pending.replace(table)
    finally:
        pending.unlink(missing_ok=True)
    record = {**identity, "ingredient_mapping": definitions, "statistics_sha256": sha256_file(table)}
    save_checkpoint(checkpoint, record)
    return record


def evaluate_drug_adr_freq(directory, record, cohort, rows, size, vocab_path):
    if not len(rows) or size < 1:
        raise ValueError("The number of evaluation cases and batch size must be positive")
    table = directory / STATS_FILE
    if sha256_file(table) != record["statistics_sha256"]:
        raise ValueError("Frequency statistics differ from the frozen training record")
    stats = Frequencies.load(table)
    if stats.cases != record["train_cases"] or len(stats.global_counts) != len(record["labels"]):
        raise ValueError("Frequency statistics have a different case count or label dimension from the training record")
    vocab, _ = Vocabulary.read(vocab_path, record["ingredient_mapping"], frozen_names=stats.names)
    rank = lru_cache(maxsize=512)(Scorer(stats).rank)
    local = {label: i for i, label in enumerate(cohort.labels)}
    mapping = torch.tensor([local.get(label, -1) for label in record["labels"]], dtype=torch.long)
    sums, covered_sums, coverage = Counter(), Counter(), Counter()
    for x, y, has_ps, incomplete in case_blocks(cohort, rows, vocab, size):
        profiles = (tuple(x.indices[a:b]) for a, b in zip(x.indptr[:-1], x.indptr[1:]))
        ranked = torch.from_numpy(np.stack([rank(known) for known in profiles]))
        truth = torch.from_numpy(y.astype(bool).toarray())
        batch_metrics = ranking_sums(ranked, truth, mapping)
        sums.update(batch_metrics)
        count = np.diff(x.indptr)
        known = count > 0
        coverage.update(
            cases=len(count), covered=int(known.sum()), partial=int((known & incomplete).sum()),
            multiple=int((count > 1).sum()), no_ps=int((~has_ps).sum()),
            no_known_ingredient=int((has_ps & ~known).sum()),
        )
        if known.all():
            covered_sums.update(batch_metrics)
        elif known.any():
            mask = torch.from_numpy(known)
            covered_sums.update(ranking_sums(ranked[mask], truth[mask], mapping))
    cases, covered = coverage["cases"], coverage["covered"]
    if cases != len(rows):
        raise ValueError("Some evaluation cases have no corresponding annual index")
    return {
        "cases": cases,
        **{k: v / cases for k, v in sums.items()},
        "drug_coverage": {
            **coverage,
            "fallback": cases - covered,
            "coverage_rate": covered / cases,
            "fallback_rate": (cases - covered) / cases,
            "covered_ranking": {k: v / covered for k, v in covered_sums.items()} if covered else None,
        },
    }


def main():
    parser = cohort_parser("Fit Drug-ADR-Freq on historical training cases and evaluate the historical test set", choices=False)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--ingredient-aliases", type=Path, help="Optional CSV of verified ingredient mappings")
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Batch size must be positive")
    cohort = Cohort(dataset_paths(data_settings(args.config)))
    vocab_path = checked_drug_vocab(cohort)
    aliases = read_aliases(args.ingredient_aliases)
    args.output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.output / ".run.lock"), timeout=0):
        record = fit_checkpoint(args.output, cohort, vocab_path, aliases)
        metrics = evaluate_drug_adr_freq(
            args.output, record, cohort, cohort.rows["test"], args.batch_size, vocab_path
        )
        write_json(args.output / "test.json", {"model": MODEL_NAME, "split": "test", **metrics})
        print(metrics)


if __name__ == "__main__":
    main()
