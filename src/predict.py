"""Generate Top-K labels from existing case graphs or unlabeled JSONL cases."""

import json
import os
import tempfile
from itertools import islice
from pathlib import Path

import torch
from torch_geometric.data import Batch

from src.graph.constants import case_edge_types
from src.graph.dataset import CASE_NODE_TYPES
from src.graph.inference import CaseEncoders, InputCase
from src.settings import cohort_parser, data_settings, dataset_paths
from src.training.cli import device_of
from src.training.data import Cohort
from src.training.engine import make_model, rank_labels, restore_model


def input_batches(path, encoders, ablation, size):
    with path.open(encoding="utf-8-sig") as fp:
        records = (json.loads(line) for line in fp if line.strip())
        while block := list(islice(records, size)):
            yield (
                [r.get("CASEID") for r in block],
                Batch.from_data_list([InputCase(r, encoders, ablation)[0] for r in block]),
            )


@torch.inference_mode()
def main():
    parser = cohort_parser("Rank Top-K ADR labels for cases", choices=False)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--caseid", type=int, nargs="+", help="One or more historical CASEIDs with existing case graphs")
    selection.add_argument("--input", type=Path, help="One unlabeled case JSON object per line")
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--encoder-device", default="auto")
    args = parser.parse_args()
    if min(args.top_k, args.batch_size) < 1:
        parser.error("top-k and batch size must be positive")
    if args.output.resolve() in {p.resolve() for p in (args.input, args.checkpoint) if p is not None}:
        parser.error("Output path matches the input or checkpoint")
    cfg = data_settings(args.config)
    device = device_of(args.device)
    record = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if record.get("model") != "hif_adr":
        parser.error("This entry point requires an HIF-ADR checkpoint")
    labels, mode = record["labels"], record["ablation"]
    if args.input:
        drop = mode == "no-regimen"
        metadata = (tuple(n for n in CASE_NODE_TYPES if n != "regimen" or not drop), case_edge_types(drop))
        model = make_model("hif_adr", record["config"], metadata, len(labels)).to(device)
        model.load_state_dict(record["state_dict"])
        encoders = CaseEncoders(cfg, record["encoders"], str(device_of(args.encoder_device)))
        batches = input_batches(args.input, encoders, mode, args.batch_size)
    else:
        cohort = Cohort(dataset_paths(cfg), mode)
        model = restore_model(record, cohort, device)
        rows = cohort.select_ids(args.caseid)
        batches = ((b["case"].CASEID.tolist(), b) for b in cohort.loader(rows, args.batch_size))
    model.eval()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    written = 0
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=args.output.parent, delete=False
        ) as fp:
            temp = Path(fp.name)
            for ids, batch in batches:
                scores = model(batch.to(device)).float()
                order = rank_labels(scores, args.top_k)
                values = scores.gather(1, order).tolist()
                for caseid, indices, logits in zip(ids, order.tolist(), values):
                    ranked = [{"pt": labels[j], "score": value} for j, value in zip(indices, logits)]
                    fp.write(json.dumps({"CASEID": caseid, "ranked_pts": ranked}, ensure_ascii=False) + "\n")
                    written += 1
        if not written:
            raise ValueError("Input contains no cases")
        os.replace(temp, args.output)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
    print(f"Wrote candidate labels for {written} cases")


if __name__ == "__main__":
    main()
