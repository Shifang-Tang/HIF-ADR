"""Verify row order and embeddings across streaming interruptions, resuming, and publication."""

import csv
from dataclasses import replace

import numpy as np
import pytest

from src.encoding import pipeline
from src.encoding.common import read_json
from src.encoding.encoders import EncodeBatchResult
from src.encoding.pipeline import RunOptions, encode_work_item, prepare_signature, resolve_work_items, validate_work_item
from src.settings import DatasetPaths


class Encoder:
    dimension = 768
    inference_batch_size = 2

    def __init__(self, fail_after=None):
        self.calls = 0
        self.fail_after = fail_after

    def encode(self, texts):
        if self.calls == self.fail_after:
            raise RuntimeError("Simulated encoding interruption")
        self.calls += 1
        counts = np.array([len(text) for text in texts], dtype=np.int32)
        vectors = np.repeat(counts[:, None], self.dimension, axis=1).astype(np.float32)
        return EncodeBatchResult(vectors, counts > 202, counts)


def inputs(tmp_path, output):
    source = tmp_path / "data"
    source.mkdir(exist_ok=True)
    with (source / "smiles_vocab.csv").open("w", encoding="utf-8", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(["smiles_id", "SMILES"])
        writer.writerows(enumerate(["C", "CC", "CCC", "C" * 205, "CO"]))
    model = tmp_path / "model"
    model.mkdir(exist_ok=True)
    (model / "config.json").write_text("{}", encoding="utf-8")
    work = resolve_work_items(DatasetPaths(tmp_path / "work", source), ["smiles"], [], output)[0]
    opts = RunOptions(batch_size=2, csv_chunk_size=3, checkpoint_interval_rows=2)
    signature, rows = prepare_signature(work, opts, model, "float32", {"resolved_device": "cpu"})
    return work, opts, signature, rows


def assert_equal_outputs(first, second):
    for name in ("smiles_embeddings.npy", "smiles_token_counts.npy", "smiles_truncated_mask.npy"):
        np.testing.assert_array_equal(np.load(first.output_dir / name), np.load(second.output_dir / name))


def test_encoding_resume_keeps_all_rows(tmp_path):
    reference, opts, signature, rows = inputs(tmp_path, tmp_path / "reference")
    encode_work_item(reference, Encoder(), opts, signature, rows)
    resumed, opts, signature, rows = inputs(tmp_path, tmp_path / "resumed")
    with pytest.raises(RuntimeError, match="interruption"):
        encode_work_item(resumed, Encoder(fail_after=1), opts, signature, rows)
    encode_work_item(resumed, Encoder(), replace(opts, resume=True), signature, rows)
    assert_equal_outputs(reference, resumed)
    assert validate_work_item(resumed, signature)["rows"] == 5
    assert not list(resumed.output_dir.glob("*.partial.npy"))


def test_publish_resume_needs_no_model(tmp_path, monkeypatch):
    work, opts, signature, rows = inputs(tmp_path, tmp_path / "output")
    original = pipeline._replace_published_file
    calls = 0

    def interrupted(source, destination):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("Simulated publication interruption")
        original(source, destination)

    monkeypatch.setattr(pipeline, "_replace_published_file", interrupted)
    with pytest.raises(RuntimeError, match="publication interruption"):
        encode_work_item(work, Encoder(), opts, signature, rows)
    monkeypatch.setattr(pipeline, "_replace_published_file", original)
    encode_work_item(work, None, replace(opts, resume=True), signature, rows)
    assert validate_work_item(work, signature)["rows"] == 5
    manifest = read_json(work.output_path.with_suffix(".manifest.json"))
    assert manifest["statistics"]["truncated_rows"] == 1


def test_encoding_rejects_reordered_ids(tmp_path):
    work, opts, _, _ = inputs(tmp_path, tmp_path / "output")
    text = work.source_path.read_text(encoding="utf-8").replace("0,C\n", "9,C\n")
    work.source_path.write_text(text, encoding="utf-8")
    signature, rows = prepare_signature(work, opts, tmp_path / "model", "float32", {})
    with pytest.raises(ValueError, match="physical row"):
        encode_work_item(work, Encoder(), opts, signature, rows)
