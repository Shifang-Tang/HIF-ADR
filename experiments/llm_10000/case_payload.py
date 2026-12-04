"""Build case inputs for large language models."""

import csv
import json
from itertools import groupby


def iter_case_context(directory):
    """Read the two annual tables case by case using report IDs and drug sequences."""
    with (
        (directory / "case.csv").open(encoding="utf-8-sig", newline="") as case_file,
        (directory / "drug_context.csv").open(encoding="utf-8-sig", newline="") as drug_file,
    ):
        groups = groupby(csv.DictReader(drug_file), key=lambda row: row["PRIMARYID"])
        seen_cases = set()
        for case in csv.DictReader(case_file):
            caseid = case["CASEID"]
            if caseid in seen_cases:
                raise ValueError("Duplicate CASEID")
            seen_cases.add(caseid)
            group = next(groups, None)
            if group is None or group[0] != case["PRIMARYID"]:
                raise ValueError("Case and drug record orders do not match")
            drugs = list(group[1])
            if any(drug["CASEID"] != caseid for drug in drugs):
                raise ValueError("Case and drug CASEIDs do not match")
            sequences = [int(drug["drug_seq"]) for drug in drugs]
            if sequences != json.loads(case["drug_seq"]) or sequences != sorted(set(sequences)):
                raise ValueError("Drug sequences are duplicated, missing, or unsorted")
            if any(drug["role_cod"] not in {"PS", "SS", "I", "C"} for drug in drugs):
                raise ValueError("Invalid drug role found")
            yield case, drugs
        if next(groups, None) is not None:
            raise ValueError("Orphan drug records found")


def compact_json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def nullable(value):
    return None if value == "NaN" or value is None else value


def medication(row):
    indications = nullable(row["Indications"])
    return {
        "drug_seq": int(row["drug_seq"]),
        "drug": nullable(row["Drugs"]),
        "smiles": nullable(row["SMILES"]),
        "role": nullable(row["role_cod"]),
        "indications": json.loads(indications) if indications is not None else None,
        "regimen": nullable(row["Regimens"]),
    }


def case_object(case_row, drug_rows):
    """Preserve drug sequence links; exclude true labels and report IDs from model text."""
    drug_rows = list(drug_rows)
    drugs = sorted((medication(row) for row in drug_rows), key=lambda row: row["drug_seq"])
    actual = [row["drug_seq"] for row in drugs]
    expected = sorted(int(seq) for seq in json.loads(case_row["drug_seq"]))
    if actual != expected or len(set(actual)) != len(actual):
        raise ValueError("Drug sequences are missing, duplicated, or inconsistent with the case table; input construction stopped")
    if any(row["PRIMARYID"] != case_row["PRIMARYID"] for row in drug_rows):
        raise ValueError("Drug context belongs to a different report")
    return {"demographic": nullable(case_row["Demographic"]), "medications": drugs}
