"""Align published case splits with annual case graphs."""

import os
import tempfile

import numpy as np
import pandas as pd
from filelock import FileLock

from src.encoding.common import read_json, sha256_file
from src.graph.constants import CASE_READOUT
from src.graph.splits import _splitmix64_priority, annual_counts
from src.settings import as_dataset_paths, cohort_parser, data_settings, dataset_paths, write_json

SPLITS = ("train", "validation", "test")


def published_rows(path, caseids, primaryids):
    """Verify fixed splits by annual row ID and both report IDs, allowing reordered source rows."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    columns = ["year", "case_row_id", "PRIMARYID", "CASEID", "split"]
    groups = {year: np.full(len(ids), -1, dtype=np.int8) for year, ids in caseids.items()}
    with pq.ParquetFile(path) as source:
        schema = source.schema_arrow
        if not set(columns).issubset(schema.names):
            raise ValueError("case_splits.parquet lacks year, row ID, case identifiers, or split columns")
        if not all(pa.types.is_integer(schema.field(name).type) for name in columns[:-1]):
            raise ValueError("Split years, row IDs, and case identifiers must be integers")
        for batch in source.iter_batches(columns=columns):
            frame = batch.to_pandas()
            if frame.isna().any().any():
                raise ValueError("Case splits contain null values")
            for year, rows in frame.groupby("year", sort=False):
                if year not in groups:
                    raise ValueError(f"Case split table year {year} is missing case graphs")
                idx = rows["case_row_id"].to_numpy()
                target = groups[year]
                if np.any(idx < 0) or np.any(idx >= len(target)):
                    raise ValueError(f"{year} split case row ID is out of bounds")
                if len(np.unique(idx)) != len(idx) or np.any(target[idx] >= 0):
                    raise ValueError(f"{year} split contains duplicate case row IDs")
                if not np.array_equal(caseids[year][idx], rows["CASEID"]) or not np.array_equal(
                    primaryids[year][idx], rows["PRIMARYID"]
                ):
                    raise ValueError(f"{year} split identifiers differ from the case graph")
                codes = pd.Categorical(rows["split"], categories=SPLITS).codes
                if np.any(codes < 0):
                    raise ValueError("split must be train, validation, or test")
                target[idx] = codes
    splits = {}
    for year, target in groups.items():
        if np.any(target < 0):
            raise ValueError(f"{year} split does not cover all cases")
        for code, name in enumerate(SPLITS):
            splits[f"{year}_{name}"] = np.flatnonzero(target == code)
    return splits


def build_split(root, seed=42):
    inputs = as_dataset_paths(root)
    graph = inputs.work / "graphs" / CASE_READOUT
    ids = {
        int(p.name): np.load(p / "caseid.npy", mmap_mode="r")
        for p in sorted(graph.iterdir())
        if p.name.isdigit() and (p / "manifest.json").is_file()
    }
    if not ids:
        raise ValueError("Missing annual case graphs")
    combined = np.concatenate(list(ids.values()))
    if len(np.unique(combined)) != len(combined):
        raise ValueError("The same CASEID appears in multiple cases")
    del combined
    manifests, primaryids = {}, {}
    for year in ids:
        directory = graph / str(year)
        manifest = read_json(directory / "manifest.json")
        for name in ("caseid", "primaryid"):
            if sha256_file(directory / f"{name}.npy") != manifest["files"][name]["sha256"]:
                raise ValueError(f"{year} case indexes differ from the graph manifest")
        primaryids[year] = np.load(directory / "primaryid.npy", mmap_mode="r")
        manifests[str(year)] = manifest["signature_sha256"]
    if inputs.data is not None:
        path = inputs.data / "case_splits.parquet"
        splits = published_rows(path, ids, primaryids)
        counts = {y: {name: len(splits[f"{y}_{name}"]) for name in SPLITS} for y in ids}
        source = {"case_splits_sha256": sha256_file(path)}
    else:
        counts = annual_counts({y: len(values) for y, values in ids.items()})
        splits = {}
        for year, values in ids.items():
            order = np.lexsort((values, _splitmix64_priority(values, seed)))
            bounds = np.cumsum([counts[year]["train"], counts[year]["validation"]])
            for name, part in zip(SPLITS, np.split(order, bounds)):
                splits[f"{year}_{name}"] = np.sort(part)
        source = {"seed": seed}
    directory = inputs.work / "splits"
    directory.mkdir(parents=True, exist_ok=True)
    with FileLock(directory / "build.lock"):
        with tempfile.NamedTemporaryFile(dir=directory, suffix=".npz", delete=False) as fp:
            temp = fp.name
        try:
            np.savez(temp, **splits)
            os.replace(temp, directory / "rows.npz")
        finally:
            if os.path.exists(temp):
                os.unlink(temp)
        record = {
            **source,
            "annual_counts": counts,
            "graphs": manifests,
            "rows_sha256": sha256_file(directory / "rows.npz"),
        }
        write_json(directory / "manifest.json", record)
    return record


if __name__ == "__main__":
    args = cohort_parser("Convert fixed splits to annual case row IDs", choices=False).parse_args()
    cfg = data_settings(args.config)
    print(build_split(dataset_paths(cfg), int(cfg.get("split_seed", 42)))["annual_counts"])
