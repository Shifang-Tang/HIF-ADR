"""Shared public entry points for the main model and baselines."""

from pathlib import Path

import torch
from filelock import FileLock

from src.settings import ROOT, cohort_parser, data_settings, dataset_paths, read_config, write_json

from .data import Cohort
from .engine import evaluate, fit, restore_model


def device_of(value):
    return (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if value == "auto"
        else torch.device(value)
    )


def training_main(baseline=False):
    parser = cohort_parser("Train and select a checkpoint using the full validation set", choices=False)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume", action="store_true")
    if baseline:
        parser.add_argument("--model", required=True, choices=("mlp", "transformer", "gat", "rgcn"))
    else:
        parser.add_argument("--variant", default="full", choices=("full", "without_regimen", "only_ps"))
    parser.add_argument(
        "--model-config",
        type=Path,
        default=ROOT / "configs" / ("baselines.yaml" if baseline else "hif_adr.yaml"),
    )
    args = parser.parse_args()
    opts = read_config(args.model_config)
    mode = "none" if baseline else read_config(ROOT / "configs" / "ablations.yaml")[args.variant]
    cohort = Cohort(dataset_paths(data_settings(args.config)), mode)
    args.output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.output / ".run.lock"), timeout=0):
        print(
            fit(
                args.model if baseline else "hif_adr",
                mode,
                opts,
                cohort,
                args.output,
                device_of(args.device),
                args.resume,
            )
        )


def evaluation_main(baseline=False):
    parser = cohort_parser("Evaluate frozen checkpoints on historical data", choices=False)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if args.checkpoint.resolve() == args.output.resolve():
        parser.error("Write results to a separate JSON file")
    record = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    allowed = {"mlp", "transformer", "gat", "rgcn"} if baseline else {"hif_adr"}
    if record["model"] not in allowed:
        parser.error("Checkpoint type does not match the entry point")
    device = device_of(args.device)
    cohort = Cohort(dataset_paths(data_settings(args.config)), record["ablation"])
    model = restore_model(record, cohort, device)
    cfg = record["config"]
    metrics = evaluate(
        model,
        record["labels"],
        cohort,
        cohort.rows[args.split],
        cfg["evaluation_batch_size"],
        device,
        max_nodes=cfg.get("graph_microbatch_max_nodes", 90_000),
        max_edges=cfg.get("graph_microbatch_max_edges", 140_000),
    )
    write_json(
        args.output,
        {
            "model": record["model"],
            "epoch": record["epoch"],
            "split": args.split,
            "data_identity": cohort.identity,
            **metrics,
        },
    )
    print(metrics)
