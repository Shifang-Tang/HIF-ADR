"""Check relations across chunk boundaries, empty tables, and case identity validation."""

import pandas as pd
import pytest

from src.graph.indexing import _iter_complete_relation_groups


@pytest.mark.parametrize("chunk_size", [1, 2, 3, 20])
def test_relation_groups_remain_whole(tmp_path, chunk_size):
    cases = pd.DataFrame({"PRIMARYID": [11, 22, 33], "CASEID": [1, 2, 3]})
    source = pd.DataFrame({"PRIMARYID": [11, 11, 11, 33, 33], "CASEID": [1, 1, 1, 3, 3], "label_pt_id": [1, 2, 3, 4, 5]})
    path = tmp_path / "labels.csv"
    source.to_csv(path, index=False)
    groups = list(_iter_complete_relation_groups(path, list(source), {c: "int64" for c in source}, cases, chunk_size, path.name))
    result = pd.concat(groups, ignore_index=True)
    assert result.case_row.tolist() == [0, 0, 0, 2, 2]
    assert result.label_pt_id.tolist() == [1, 2, 3, 4, 5]
    assert sum((group.PRIMARYID == 11).any() for group in groups) == 1
    assert sum((group.PRIMARYID == 33).any() for group in groups) == 1


def test_empty_relation_table(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_text("PRIMARYID,CASEID,label_pt_id\n", encoding="utf-8")
    cases = pd.DataFrame({"PRIMARYID": [11], "CASEID": [1]})
    columns = ["PRIMARYID", "CASEID", "label_pt_id"]
    assert list(_iter_complete_relation_groups(path, columns, {c: "int64" for c in columns}, cases, 2, path.name)) == []
