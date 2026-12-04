"""Sample historical test cases with a fixed seed and rebuild inputs and offline truth."""

import json
import os
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

import numpy as np
from filelock import FileLock

from src.settings import cohort_parser, data_settings, dataset_paths, digest
from src.training.data import Cohort

from .case_payload import case_object, compact_json, iter_case_context
from .store import content_hash


def select_cases(test_ids, size=10000):
    ordered = np.sort(np.asarray(test_ids, dtype=np.int64))
    if not 0 < size <= len(ordered) or len(np.unique(ordered)) != len(ordered):
        raise ValueError("Insufficient test cases or duplicate CASEIDs")
    np.random.Generator(np.random.PCG64(42)).shuffle(ordered)
    return ordered[:size].tolist()


def prepare(cohort, output, size, expected=None):
    ids = select_cases(cohort.column("caseid")[cohort.rows["test"]], size)
    fingerprint = digest(ids)
    if expected and fingerprint != expected:
        raise ValueError("Sampled membership differs from the specified checksum")
    rank = {key: i + 1 for i, key in enumerate(ids)}
    index = {name: i for i, name in enumerate(cohort.labels)}
    output.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output) + ".lock", timeout=0):
        if output.exists():
            raise FileExistsError("The target subset already exists; reuse it or choose a new path")
        with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as fp:
            tmp = Path(fp.name)
        try:
            with closing(sqlite3.connect(tmp)) as db, db:
                db.executescript("""
                    CREATE TABLE metadata(json TEXT NOT NULL);
                    CREATE TABLE cases(rank INTEGER PRIMARY KEY, caseid INTEGER NOT NULL UNIQUE,
                        primaryid INTEGER NOT NULL, payload TEXT NOT NULL, truth TEXT NOT NULL);
                """)
                for year in cohort.years:
                    for case, drugs in iter_case_context(cohort.inputs.year_dir(year)):
                        caseid = int(case["CASEID"])
                        if caseid not in rank:
                            continue
                        payload = case_object(case, drugs)
                        truth = sorted({index[pt] for pt in json.loads(case["label_pt"])})
                        if not truth:
                            raise ValueError(f"CASEID {caseid} has no reported labels")
                        db.execute(
                            "INSERT INTO cases VALUES(?,?,?,?,?)",
                            (
                                rank[caseid],
                                caseid,
                                int(case["PRIMARYID"]),
                                compact_json(payload),
                                compact_json(truth),
                            ),
                        )
                if db.execute("SELECT COUNT(*) FROM cases").fetchone()[0] != size:
                    raise ValueError("Cleaned inputs were not found for some sampled cases")
                meta = {
                    "seed": 42,
                    "cases": size,
                    "membership_sha256": fingerprint,
                    "split_identity": cohort.identity,
                    "content_sha256": content_hash(db),
                    "labels": cohort.labels,
                    "vocabulary_sha256": digest(cohort.labels),
                }
                db.execute("INSERT INTO metadata VALUES(?)", (compact_json(meta),))
            os.replace(tmp, output)
        finally:
            tmp.unlink(missing_ok=True)
    return fingerprint


def main():
    parser = cohort_parser("Build a fixed 10,000-case subset from the historical test set", choices=False)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--size", type=int, default=10000, help="Use 10000 for the full comparison")
    parser.add_argument("--expected-membership", help="Optional checksum of CASEID order in an existing fixed subset")
    args = parser.parse_args()
    cohort = Cohort(dataset_paths(data_settings(args.config)))
    print(prepare(cohort, args.output, args.size, args.expected_membership))


if __name__ == "__main__":
    main()
