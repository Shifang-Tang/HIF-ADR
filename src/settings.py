"""Read release configurations and resolve local paths."""

import argparse
import csv
import hashlib
import json
import os
import re
import tempfile
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "data.yaml"


def read_config(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError(f"Configuration must be a key-value mapping: {path}")
    return config


def data_settings(path):
    path = Path(path).resolve()
    data = read_config(path)
    for key in ("data_root", "workspace", "llama", "molformer"):
        value = data.get(key)
        if value is not None:
            data[key] = (path.parent / Path(value).expanduser()).resolve()
    return data


def temporal_date_window(config):
    """Read temporal receipt dates, using project defaults for older same-quarter configurations."""
    keys = ("temporal_start_date", "temporal_end_date")
    if not any(key in config for key in keys):
        defaults = read_config(DEFAULT_CONFIG)
        if str(config["temporal_quarter"]).upper() == defaults["temporal_quarter"]:
            config = defaults
    try:
        start, end = (date.fromisoformat(str(config[key])) for key in keys)
    except (KeyError, ValueError) as exc:
        raise ValueError("Set valid temporal_start_date and temporal_end_date values in the configuration") from exc
    if start > end:
        raise ValueError("The temporal receipt start date must not be later than the end date")
    return {"date_field": "FDA_DT", "start_date": start.isoformat(), "end_date": end.isoformat()}


def cohort_parser(description, *, choices=True):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Data path configuration")
    if choices:
        parser.add_argument("--cohort", choices=("historical", "temporal"), default="historical")
    return parser





@dataclass(frozen=True)
class DatasetPaths:
    """Locate cohort input tables and the working directory."""

    work: Path
    data: Path | None = None
    quarter: str | None = None

    @property
    def tables(self):
        return self.data if self.data is not None else self.work / "cleaned"

    @property
    def vocab(self):
        return self.data if self.data is not None else self.work / "indexes"

    @property
    def label_file(self):
        return self.tables / ("label_pt_union.csv" if self.quarter else "label_pt.csv")

    def year_dir(self, year, *, indexed=False):
        base = self.vocab if indexed else self.tables
        if self.quarter:
            if int(year) != int(self.quarter[:4]):
                raise ValueError(f"{self.quarter} data directory does not contain year {year}.")
            return base
        return base / str(year)

    def years(self):
        if not self.tables.is_dir():
            raise FileNotFoundError(f"Data directory not found: {self.tables}")
        if self.quarter:
            return [int(self.quarter[:4])]
        years = sorted(
            int(p.name) for p in self.tables.iterdir() if p.is_dir() and re.fullmatch(r"[0-9]{4}", p.name)
        )
        if not years:
            raise ValueError(f"No annual directories found under {self.tables}.")
        return years


def dataset_paths(config, cohort="historical"):
    work = config["workspace"] / cohort
    data = config.get("data_root")
    if cohort == "temporal" and data is not None:
        quarter = str(config["temporal_quarter"]).upper()
        if not re.fullmatch(r"[0-9]{4}Q[1-4]", quarter):
            raise ValueError(f"Invalid temporal quarter format: {quarter}")
        return DatasetPaths(work, data / quarter, quarter)
    return DatasetPaths(work, data)


def as_dataset_paths(directory):
    return directory if isinstance(directory, DatasetPaths) else DatasetPaths(Path(directory))


def load_labels(directory):
    with as_dataset_paths(directory).label_file.open(encoding="utf-8-sig", newline="") as fp:
        rows = list(csv.DictReader(fp))
    if [int(r["label_pt_id"]) for r in rows] != list(range(len(rows))):
        raise ValueError("Label IDs must be consecutive and start at zero")
    labels = [r["label_pt"] for r in rows]
    if not labels or len(set(labels)) != len(labels):
        raise ValueError("Label vocabulary is empty or contains duplicates")
    return labels


def digest(value):
    raw = json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", suffix=".tmp", dir=path.parent, delete=False
    ) as fp:
        tmp = Path(fp.name)
        try:
            json.dump(value, fp, ensure_ascii=False, indent=2, allow_nan=False)
            fp.write("\n")
        except BaseException:
            fp.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
