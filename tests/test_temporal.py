"""Check the receipt-date window used for temporal evaluation."""

import sys

import pytest

from experiments.temporal import evaluate
from src.settings import write_json


def test_evaluation_rejects_unfiltered_quarter(tmp_path, monkeypatch):
    config = tmp_path / "data.yaml"
    config.write_text("workspace: .\ntemporal_quarter: 2026Q1\n", encoding="utf-8")
    write_json(tmp_path / "historical/cleaned/run_manifest.json", {"quarters": ["2025Q4"]})
    write_json(tmp_path / "temporal/cleaned/run_manifest.json", {
        "quarters": ["2026Q1"], "temporal_selection": {"historical_quarters": ["2025Q4"]},
    })
    monkeypatch.setattr(
        sys, "argv", ["evaluate", "--config", str(config), "--runs-root", ".", "--output", "metrics.json"],
    )
    with pytest.raises(ValueError, match="FDA_DT"):
        evaluate.main()


def test_published_report_dates_match_cases(tmp_path):
    window = {"start_date": "2026-01-01", "end_date": "2026-02-28"}
    header = "PRIMARYID,CASEID,CASEVERSION,QUARTER"
    first, second = "111,11,1,2026Q1", "122,12,2,2026Q1"
    (tmp_path / "case.csv").write_text(f"{header}\n{first}\n{second}\n", encoding="utf-8")
    dates = tmp_path / "report_dates.csv"
    valid = f"{header},FDA_DT\n{second},20260228\n{first},20260101\n"
    dates.write_text(valid, encoding="utf-8")
    assert evaluate.check_report_dates(tmp_path, "2026Q1", window) == 2
    for old, new, error in (
        ("20260228", "20260301", "FDA_DT"),
        (second, first, "duplicate"),
        ("122,12,2", "121,12,1", "date"),
    ):
        dates.write_text(valid.replace(old, new), encoding="utf-8")
        with pytest.raises(ValueError, match=error):
            evaluate.check_report_dates(tmp_path, "2026Q1", window)
