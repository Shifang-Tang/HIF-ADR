"""Compare six frozen methods on new cases within the specified quarter and receipt dates."""

import csv
from datetime import date
from pathlib import Path

import numpy as np
import torch

from src.baselines.drug_adr_freq import MODEL_NAME, evaluate_drug_adr_freq
from src.baselines.ingredient_counts import checked_drug_vocab
from src.encoding.common import read_json, sha256_file
from src.settings import cohort_parser, data_settings, dataset_paths, temporal_date_window, write_json
from src.training.cli import device_of
from src.training.data import Cohort
from src.training.engine import evaluate, restore_model


def check_report_dates(directory, quarter, window):
    """Verify receipt dates and cohort membership by report identity; date rows may be reordered."""
    start = date.fromisoformat(window["start_date"])
    end = date.fromisoformat(window["end_date"])
    fields = ("PRIMARYID", "CASEID", "CASEVERSION", "QUARTER")
    reports = set()
    with (directory / "report_dates.csv").open(encoding="utf-8-sig", newline="") as fp:
        for row in csv.DictReader(fp):
            key = tuple(row[name] for name in fields)
            raw = row["FDA_DT"]
            try:
                received = date.fromisoformat(raw)
            except (ValueError, TypeError) as exc:
                raise ValueError(f"Invalid FDA_DT: {raw}") from exc
            if received.strftime("%Y%m%d") != raw or not start <= received <= end:
                raise ValueError(f"FDA_DT does not match the configured receipt date window or format: {raw}")
            if key in reports or row["QUARTER"] != quarter:
                raise ValueError("The date table contains duplicate reports or reports from another quarter")
            reports.add(key)
    count = len(reports)
    with (directory / "case.csv").open(encoding="utf-8-sig", newline="") as fp:
        for row in csv.DictReader(fp):
            key = tuple(row[name] for name in fields)
            if key not in reports:
                raise ValueError("A temporal case has no matching report date, or the case table contains duplicate reports")
            reports.remove(key)
    if reports or not count:
        raise ValueError("Temporal date and case tables differ in membership or are empty")
    return count


def temporal_source(historical, temporal, quarter, window):
    year = quarter[:4]
    if temporal.data is not None:
        count = check_report_dates(temporal.data, quarter, window)
        hashes = {
            "case": sha256_file(temporal.data / "case.csv"),
            "case_label_index": sha256_file(temporal.data / "case_label_truth_index.csv"),
        }
        return count, hashes
    manifest = read_json(temporal.tables / "run_manifest.json")
    previous = read_json(historical.tables / "run_manifest.json")
    selection = manifest.get("temporal_selection", {})
    if manifest["quarters"] != [quarter] or selection.get("historical_quarters") != previous["quarters"]:
        raise ValueError("The temporal manifest differs from the configured historical range or target quarter")
    if any(selection.get(key) != value for key, value in window.items()):
        raise ValueError("The temporal cleaning manifest uses a different FDA_DT window; check the temporal data")
    return manifest["annual_counts"][year]["case_rows"], {"case": manifest["sha256"][f"{year}/case.csv"]}


def main():
    parser = cohort_parser("Evaluate six frozen methods on a subsequent quarter", choices=False)
    parser.add_argument("--runs-root", type=Path, required=True, help="Parent directory containing the output directories of all six methods")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Batch size must be positive")
    config = data_settings(args.config)
    quarter = str(config["temporal_quarter"]).upper()
    window = temporal_date_window(config)
    history = dataset_paths(config)
    temporal = dataset_paths(config, "temporal")
    count, hashes = temporal_source(history, temporal, quarter, window)
    cohort = Cohort(temporal, with_split=False)
    sources = cohort.parts[0].manifest["signature"]["sources"]
    if (
        cohort.years != [int(quarter[:4])]
        or len(cohort.graphs) != count
        or any(sources[name]["sha256"] != value for name, value in hashes.items())
    ):
        raise ValueError("Temporal case graphs differ from the current cases or ground truth; rebuild the graphs")
    historical = Cohort(history)
    if temporal.data is not None and cohort.labels[: len(historical.labels)] != historical.labels:
        raise ValueError("The temporal union vocabulary is inconsistent with historical label IDs")
    rows = np.arange(len(cohort.graphs))
    device = device_of(args.device)
    results = {}
    for name in ("hif_adr", MODEL_NAME, "mlp", "transformer", "gat", "rgcn"):
        directory = args.runs_root / name
        record = torch.load(directory / "model.pt", weights_only=True, map_location="cpu")
        if (
            record["model"] != name
            or record.get("ablation", "none") != "none"
            or record["data_identity"] != historical.identity
            or record["labels"] != historical.labels
        ):
            raise ValueError(f"{name} checkpoint differs from the historical split, vocabulary, or full-model configuration")
        if name == MODEL_NAME:
            vocab_path = checked_drug_vocab(cohort)
            results[name] = evaluate_drug_adr_freq(directory, record, cohort, rows, args.batch_size, vocab_path)
        else:
            model = restore_model(record, cohort, device, historical=False)
            results[name] = evaluate(model, record["labels"], cohort, rows, args.batch_size, device)
            del model
        print(name, results[name]["ndcg@10"], flush=True)
    write_json(
        args.output,
        {
            "quarter": quarter,
            **window,
            "historical_identity": historical.identity,
            "temporal_identity": cohort.identity,
            "cases": len(rows),
            "new_terms": len(set(cohort.labels) - set(historical.labels)),
            "metrics": results,
        },
    )


if __name__ == "__main__":
    main()
