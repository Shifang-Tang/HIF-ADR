"""Check ingredient frequencies, frozen rankings, and temporal truth with hand-calculable cases."""

import csv
from types import SimpleNamespace

import numpy as np
import pytest

from src.baselines.drug_adr_freq import STATS_FILE, Scorer, evaluate_drug_adr_freq, fit_checkpoint
from src.baselines.ingredient_counts import Frequencies, checked_drug_vocab, ingredients, normalize, read_aliases
from src.encoding.common import sha256_file
from src.graph.constants import ROLE_TO_ID
from src.settings import DatasetPaths


PS, C = ROLE_TO_ID["PS"], ROLE_TO_ID["C"]


def make_cohort(root, year, terms, labels, reports, train=()):
    vocab = root / "indexes" / "drug_vocab.csv"
    vocab.parent.mkdir(parents=True)
    with vocab.open("w", encoding="utf-8-sig", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(["drug_text_id", "Drugs"])
        for i, term in enumerate(terms):
            writer.writerow([i, f"Drug name was M{i}; active ingredient was {term}."])
    folder = root / "graphs" / "case_readout" / str(year)
    folder.mkdir(parents=True)
    arrays = {
        "drug_ptr": np.cumsum([0] + [len(drugs) for drugs, _ in reports]),
        "drug_text_id": [d for drugs, _ in reports for d, _ in drugs],
        "role_id": [role for drugs, _ in reports for _, role in drugs],
        "label_ptr": np.cumsum([0] + [len(pts) for _, pts in reports]),
        "label_pt_id": [pt for _, pts in reports for pt in pts],
    }
    files = {}
    for name, values in arrays.items():
        path = folder / (name + ".npy")
        np.save(path, np.asarray(values, dtype=np.int64))
        files[name] = {"sha256": sha256_file(path)}
    signature = {"sources": {"drug_vocab": {"sha256": sha256_file(vocab)}}}
    part = SimpleNamespace(index_dir=folder, manifest={"files": files, "signature": signature})
    return SimpleNamespace(root=root, inputs=DatasetPaths(root), parts=[part], labels=labels, identity="synthetic_split",
                           offsets=np.array([0, len(reports)]), rows={"train": np.asarray(train, dtype=np.int64)})


def test_frozen_scores_and_temporal_labels(tmp_path, monkeypatch):
    historical = make_cohort(
        tmp_path / "history", 2025, ["Ａ", " a ", "B", "A\\B", "Unknown", "Z"],
        [f"PT{i}" for i in range(23)],
        [
            ([(0, PS), (1, PS), (5, C)], [0, 0, 1]), ([(3, PS)], [0, 2]),
            ([(2, PS)], [2]), ([(0, PS)], [1]), ([(5, C)], [3]),
            ([(4, PS)], [4]), ([(5, PS)], [7]),
        ],
        train=range(6),
    )
    run = tmp_path / "model"
    run.mkdir()
    vocab = checked_drug_vocab(historical)
    record = fit_checkpoint(run, historical, vocab, {})
    stats = Frequencies.load(run / STATS_FILE)
    assert stats.cases == 6 and stats.names == ("a", "b")
    assert stats.support.tolist() == [3, 2]
    assert stats.pairs.toarray()[:, :5].tolist() == [[2, 2, 1, 0, 0], [1, 0, 2, 0, 0]]
    assert stats.global_counts[:8].tolist() == [2, 2, 2, 1, 1, 0, 0, 0]
    scorer = Scorer(stats)
    ids, scores = scorer.scores((0, 1))
    actual = np.zeros(len(historical.labels))
    actual[ids] = scores
    np.testing.assert_allclose(actual[:5], [7 / 12, 1 / 3, 2 / 3, 0, 0])
    assert scorer.rank((0, 1))[:10].tolist() == [2, 0, 1, 3, 4, 5, 6, 7, 8, 9]
    assert scorer.rank(())[:10].tolist() == list(range(10))

    def unexpected_fit(*args):
        pytest.fail("Frozen frequencies for the same split should be reused directly")

    monkeypatch.setattr(Frequencies, "fit", unexpected_fit)
    assert fit_checkpoint(run, historical, vocab, {}) == record
    with pytest.raises(ValueError, match="ingredient mapping"):
        fit_checkpoint(run, historical, vocab, {"z": (("a",), False)})

    temporal = make_cohort(
        tmp_path / "temporal", 2026, ["Z", "Ｂ", "A", "A;Z"], ["NewPT", "PT2", "PT0", "PT1"],
        [([(3, PS), (1, PS), (1, PS)], [1, 0]), ([(0, PS), (2, C)], [0]), ([(1, C)], [2])],
    )
    metrics = evaluate_drug_adr_freq(run, record, temporal, np.arange(3), 2, checked_drug_vocab(temporal))
    coverage = metrics["drug_coverage"]
    assert (coverage["covered"], coverage["partial"], coverage["multiple"], coverage["fallback"]) == (1, 1, 1, 2)
    assert coverage["no_ps"] == coverage["no_known_ingredient"] == 1
    assert metrics["cases"] == 3 and metrics["recall@10"] == pytest.approx(0.5)
    assert metrics["hit@10"] == pytest.approx(2 / 3)
    assert metrics["ndcg@10"] == pytest.approx((1 + 1 / (1 + 1 / np.log2(3))) / 3)
    with (run / STATS_FILE).open("ab") as fp:
        fp.write(b"!")
    with pytest.raises(ValueError, match="Frequency statistics"):
        evaluate_drug_adr_freq(run, record, temporal, np.arange(3), 2, checked_drug_vocab(temporal))


def test_no_known_training_ingredient(tmp_path):
    cohort = make_cohort(
        tmp_path / "history", 2025, ["A"], ["PT0", "PT1"],
        [([], [1]), ([(0, C)], [0, 1]), ([(0, PS)], [1])], train=[0, 1],
    )
    path = checked_drug_vocab(cohort)
    record = fit_checkpoint(tmp_path, cohort, path, {})
    stats = Frequencies.load(tmp_path / STATS_FILE)
    assert stats.names == () and stats.pairs.shape == (0, 2)
    assert Scorer(stats).rank(()).tolist() == [1, 0]
    metrics = evaluate_drug_adr_freq(tmp_path, record, cohort, np.array([2]), 1, path)
    assert metrics["recall@1"] == 1.0 and metrics["drug_coverage"]["fallback"] == 1
    assert metrics["drug_coverage"]["covered_ranking"] is None


def test_ingredient_aliases(tmp_path):
    path = tmp_path / "aliases.csv"
    path.write_text("reported_ingredient,canonical_ingredients\nA/B,a\\b\n", encoding="utf-8")
    aliases = read_aliases(path)
    assert ingredients(normalize("Ａ/B ; b"), aliases) == (("a", "b"), False)
    assert ingredients("a\\unknown", aliases) == (("a",), True)
    assert ingredients("a with b", aliases) == ((), True)
    assert ingredients("a hydrochloride", aliases) == (("a hydrochloride",), False)
