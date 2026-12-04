"""Evaluate frozen HIF-ADR on the same fixed membership list."""

from contextlib import closing
from pathlib import Path

import torch

from src.settings import cohort_parser, data_settings, dataset_paths, write_json
from src.training.cli import device_of
from src.training.data import Cohort
from src.training.engine import evaluate, restore_model

from .store import read_db, subset_info


def main():
    parser = cohort_parser("Evaluate HIF-ADR on the fixed test subset used for the LLM comparison", choices=False)
    parser.add_argument("--subset", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    if args.batch_size < 1 or args.output.resolve() in (args.subset.resolve(), args.checkpoint.resolve()):
        parser.error("Batch size must be positive and the result path must differ from the input")
    with closing(read_db(args.subset)) as db:
        meta = subset_info(db)
        ids = [r[0] for r in db.execute("SELECT caseid FROM cases ORDER BY rank")]
    cohort = Cohort(dataset_paths(data_settings(args.config)))
    record = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    if record["model"] != "hif_adr" or record["ablation"] != "none":
        raise ValueError("Fixed-subset comparison requires a full HIF-ADR checkpoint")
    if meta["split_identity"] != cohort.identity or meta["labels"] != cohort.labels:
        raise ValueError("The subset uses a different historical split or label order")
    device = device_of(args.device)
    model = restore_model(record, cohort, device)
    rows = cohort.select_ids(ids, eligible=cohort.rows["test"])
    metrics = evaluate(model, record["labels"], cohort, rows, args.batch_size, device)
    result = {k: metrics[k] for k in ("cases", "ndcg@10", "recall@10", "hit@10")}
    write_json(args.output, {"model": "hif_adr", "membership_sha256": meta["membership_sha256"], **result})
    print(result)


if __name__ == "__main__":
    main()
