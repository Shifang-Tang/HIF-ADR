"""Verify fixed-cohort membership, order, inputs, and ground truth."""

import hashlib
import json
import sqlite3
from pathlib import Path

from src.settings import digest

from .case_payload import compact_json


def read_db(path):
    return sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)


def content_hash(con):
    sha = hashlib.sha256()
    for row in con.execute("SELECT rank,caseid,primaryid,payload,truth FROM cases ORDER BY rank"):
        sha.update((compact_json(row) + "\n").encode("utf-8"))
    return sha.hexdigest()


def subset_info(con):
    record = json.loads(con.execute("SELECT json FROM metadata").fetchone()[0])
    ids = [r[0] for r in con.execute("SELECT caseid FROM cases ORDER BY rank")]
    if (
        not ids
        or len(ids) != record["cases"]
        or digest(ids) != record["membership_sha256"]
        or content_hash(con) != record["content_sha256"]
        or digest(record["labels"]) != record["vocabulary_sha256"]
    ):
        raise ValueError("Fixed-subset membership, inputs, ground truth, or vocabulary changed")
    return record
