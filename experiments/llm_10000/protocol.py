"""Fixed prompts, original-rank parsing, and case-weighted scoring."""

import json
import math
from pathlib import Path

from .case_payload import compact_json

KS = (1, 5, 10, 20)
SYSTEM_PROMPT = (Path(__file__).parent / "prompts" / "top20.txt").read_text(encoding="utf-8").rstrip("\n")


def messages_for(case):
    """Send complete cases only, excluding candidate terms, case IDs, and true PTs."""
    if set(case) != {"demographic", "medications"}:
        raise ValueError("Case input fields do not match the frozen format")
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": compact_json({"case": case})},
    ]


def _unique_object(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError("Duplicate keys in response JSON")
        value[key] = item
    return value


def parse_ranked(text):
    value = json.loads(text, object_pairs_hook=_unique_object)
    if (
        not isinstance(value, dict)
        or set(value) != {"ranked_pts"}
        or not isinstance(value["ranked_pts"], list)
    ):
        raise ValueError("The response must be a JSON object containing only the ranked_pts array")
    return value["ranked_pts"]


def vocabulary_index(labels):
    """Ignore case and surrounding whitespace only; do not match ambiguous normalized names."""
    exact, normalized = {}, {}
    for index, name in enumerate(labels):
        if not isinstance(name, str) or not name or name in exact:
            raise ValueError("The local PT vocabulary contains invalid or duplicate names")
        exact[name] = index
        key = name.strip().casefold()
        normalized[key] = None if key in normalized else index
    return exact, normalized


def rank_metrics(slots, true_ids):
    """Keep invalid positions; divide MAP and recall by all true PTs for each case."""
    truth = set(true_ids)
    if not truth or len(slots) != 20:
        raise ValueError("Ground-truth PTs are empty or there are not exactly 20 prediction positions")
    flags = [s["status"] == "matched" and s["pt_id"] in truth for s in slots]
    metrics = {}
    for k in KS:
        hits, ap, cumulative = sum(flags[:k]), 0.0, 0
        for i, flag in enumerate(flags[:k]):
            cumulative += flag
            ap += flag * cumulative / (i + 1)
        dcg = sum(flag / math.log2(i + 2) for i, flag in enumerate(flags[:k]))
        ideal = sum(1 / math.log2(i + 2) for i in range(min(k, len(truth))))
        metrics.update(
            {
                f"hit@{k}": float(hits > 0),
                f"recall@{k}": hits / len(truth),
                f"map@{k}": ap / len(truth),
                f"ndcg@{k}": dcg / ideal,
            }
        )
    return metrics
