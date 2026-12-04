"""Check fixed-cohort membership, prompt fields, and 20 original prediction ranks."""

import json

import pytest

from experiments.llm_10000.prepare_subset import select_cases
from experiments.llm_10000.protocol import messages_for, parse_ranked, rank_metrics
from experiments.llm_10000.pt_names import load_normalizer


def test_fixed_membership_ignores_storage_order():
    reversed_list = list(range(69, -1, -1))
    assert select_cases(range(70), 20) == select_cases(reversed_list, 20)
    assert len(set(select_cases(reversed_list, 20))) == 20
    with pytest.raises(ValueError):
        select_cases([1, 1, 2], 2)


def test_prompt_has_no_target_or_identifier():
    case = {"demographic": None, "medications": []}
    assert json.loads(messages_for(case)[1]["content"]) == {"case": case}
    with pytest.raises(ValueError):
        messages_for({**case, "label_pt": ["Headache"]})
    with pytest.raises(ValueError):
        parse_ranked('{"ranked_pts":[],"ranked_pts":[]}')


def test_unknown_and_duplicate_keep_their_positions():
    norm = load_normalizer(["Headache", "Diarrhoea", "Chest pain"])
    slots = norm.match(
        [" headACHE ", "Headache", "Unrelated term", None, "diarrhea"] + ["?"] * 5 + ["Chest pain"]
    )
    assert len(slots) == 20
    assert [s["status"] for s in slots[:5]] == [
        "matched",
        "duplicate",
        "unmatched",
        "invalid_type",
        "matched",
    ]
    assert slots[11]["status"] == "missing"
    metrics = rank_metrics(slots, [0, 1, 2])
    assert metrics["recall@10"] == pytest.approx(2 / 3)
    assert metrics["recall@20"] == 1
