"""Score fixed-cohort responses offline, retaining duplicate, missing, and unmatched ranks."""

import argparse
import json
from collections import Counter
from contextlib import closing
from pathlib import Path

from src.settings import digest, write_json

from .protocol import rank_metrics
from .pt_names import DEFAULT_RULES, load_normalizer
from .store import read_db, subset_info


def score(subset, predictions, rules=DEFAULT_RULES):
    with closing(read_db(subset)) as src, closing(read_db(predictions)) as pred:
        subset_meta = subset_info(src)
        protocol = json.loads(pred.execute("SELECT json FROM protocol").fetchone()[0])
        for key in ("membership_sha256", "vocabulary_sha256", "content_sha256"):
            if protocol[key] != subset_meta[key]:
                raise ValueError("Prediction cases, inputs, or vocabulary differ from the subset")
        n = subset_meta["cases"]
        if pred.execute("SELECT COUNT(*) FROM predictions").fetchone()[0] != n:
            raise ValueError("Predictions do not cover all cases in the fixed subset")
        norm = load_normalizer(subset_meta["labels"], rules)
        truth = src.execute("SELECT rank,caseid,truth FROM cases ORDER BY rank")
        answers = pred.execute("SELECT rank,caseid,ranked FROM predictions ORDER BY rank")
        sums, status = Counter(), Counter()
        for (rank, cid, targets), (actual_rank, actual_cid, generated) in zip(truth, answers, strict=True):
            if (rank, cid) != (actual_rank, actual_cid):
                raise ValueError("Prediction order or CASEID differs from the fixed subset")
            slots = norm.match(json.loads(generated))
            status.update(item["status"] for item in slots[:10])
            sums.update(rank_metrics(slots, json.loads(targets)))
        return {
            "model": protocol["model"],
            "version": protocol["version"],
            "cases": n,
            "ndcg@10": sums["ndcg@10"] / n,
            "recall@10": sums["recall@10"] / n,
            "hit@10": sums["hit@10"] / n,
            "top10_positions": dict(status),
            "membership_sha256": subset_meta["membership_sha256"],
            "rules_sha256": digest(json.loads(Path(rules).read_text(encoding="utf-8"))),
        }


def main():
    parser = argparse.ArgumentParser(description="Evaluate Top-10 predictions offline using the Supplementary Table S1 protocol")
    parser.add_argument("--subset", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve() in (args.subset.resolve(), args.predictions.resolve()):
        parser.error("Write evaluation results to a separate JSON file")
    result = score(args.subset, args.predictions)
    write_json(args.output, result)
    print(result)


if __name__ == "__main__":
    main()
