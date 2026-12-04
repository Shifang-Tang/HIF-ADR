"""Check case splits, model fingerprints, and encoding indexes."""

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.build_random_split import published_rows
from src.encoding.common import fingerprint_model
from src.encoding.pipeline import resolve_work_items
from src.encoding.text_indexes import build_text_index, validate_text_index
from src.graph.indexing import annual_input_paths
from src.graph.splits import annual_counts
from src.settings import data_settings, dataset_paths
from src.training.data import stable_validation_indices


def test_annual_quotas_and_validation():
    counts = annual_counts({2024: 17, 2025: 23})
    assert [sum(v[k] for v in counts.values()) for k in ("train", "validation", "test")] == [32, 4, 4]
    ids = stable_validation_indices(100, 7)
    np.testing.assert_array_equal(stable_validation_indices(100, 7), ids)
    assert len(set(ids)) == 7 and max(ids) < 100


def test_weights_identity_can_move(tmp_path):
    import shutil

    first, second = tmp_path / "one", tmp_path / "two"
    first.mkdir()
    (first / "model.safetensors").write_bytes(b"abc")
    shutil.copytree(first, second, copy_function=shutil.copyfile)
    assert fingerprint_model(first) == fingerprint_model(second)
    (second / "model.safetensors").write_bytes(b"abcd")
    assert fingerprint_model(first) != fingerprint_model(second)


def test_regimen_validation_reads_the_same_source(tmp_path):
    cleaned = tmp_path / "cleaned" / "2025"
    cleaned.mkdir(parents=True)
    (cleaned / "drug_context.csv").write_text("Regimens\nDaily\nNaN\n", encoding="utf-8")
    output = tmp_path / "embeddings"
    build_text_index(tmp_path, output, "regimen", [2025], None, 1, False, False)
    saved = validate_text_index(tmp_path, output, "regimen", [2025], None)
    assert saved["unique_texts"] == 1 and saved["missing_rows"] == 1


def test_published_year_and_quarter_inputs(tmp_path):
    cfg = tmp_path / "data.yaml"
    cfg.write_text("data_root: data\nworkspace: work\ntemporal_quarter: 2026Q1\n", encoding="utf-8")
    config = data_settings(cfg)
    history = dataset_paths(config)
    temporal = dataset_paths(config, "temporal")
    annual = tmp_path / "data/2025"
    quarter = tmp_path / "data/2026Q1"
    annual.mkdir(parents=True)
    quarter.mkdir()
    assert history.years() == [2025] and temporal.years() == [2026]
    for inputs, year, tables, vocab in (
        (history, 2025, annual, annual.parent),
        (temporal, 2026, quarter, quarter),
    ):
        (tables / "drug_context.csv").write_text("Regimens\nDaily\nNaN\n", encoding="utf-8")
        out = inputs.work / "embeddings"
        build_text_index(inputs, out, "regimen", [year], None, 1, False, False)
        assert validate_text_index(inputs, out, "regimen", [year], None)["unique_texts"] == 1
        work = resolve_work_items(inputs, ["drug_text", "smiles", "indication"], [year], out)
        names = ("drug_vocab.csv", "smiles_vocab.csv", "indication_vocab.csv")
        assert [job.source_path for job in work] == [vocab / name for name in names]
        assert all(job.output_dir == out / "global" for job in work)
        assert annual_input_paths(inputs, year).case == tables / "case.csv"
        assert {p.name for p in tables.iterdir()} == {"drug_context.csv"}
    assert annual_input_paths(history, 2025).case_label_index == annual / "case_label_index.csv"
    assert annual_input_paths(temporal, 2026).case_label_index == quarter / "case_label_truth_index.csv"
    assert temporal.label_file == quarter / "label_pt_union.csv"
    with pytest.raises(ValueError):
        temporal.year_dir(2025)


def test_published_splits_follow_case_identity(tmp_path):
    path = tmp_path / "case_splits.parquet"
    rows = [
        dict(year=2025, case_row_id=1, CASEID=12, PRIMARYID=121, split="train"),
        dict(year=2025, case_row_id=0, CASEID=11, PRIMARYID=112, split="test"),
    ]
    ids, versions = {2025: np.array([11, 12])}, {2025: np.array([112, 121])}
    pq.write_table(pa.Table.from_pylist(rows), path)
    split = published_rows(path, ids, versions)
    assert split["2025_train"].tolist() == [1] and split["2025_test"].tolist() == [0]
    for invalid, error in (
        ([rows[0]], "does not cover"),
        (rows + [rows[0]], "duplicate"),
        ([dict(rows[0], PRIMARYID=122), rows[1]], "identifiers"),
        ([dict(rows[0], split="other"), rows[1]], "split"),
        ([dict(rows[0], year=2026), rows[1]], "missing case graphs"),
    ):
        pq.write_table(pa.Table.from_pylist(invalid), path)
        with pytest.raises(ValueError, match=error):
            published_rows(path, ids, versions)
