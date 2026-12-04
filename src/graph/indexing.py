from __future__ import annotations

import os
import shutil
from dataclasses import asdict, dataclass
from itertools import zip_longest
from pathlib import Path
from typing import (
    Any,
    Dict,
    Iterable,
    Iterator,
    List,
    MutableMapping,
    Optional,
    Sequence,
    Tuple,
)

import numpy as np
import pandas as pd

from src.settings import DatasetPaths, as_dataset_paths
from src.encoding.common import (
    SCHEMA_VERSION as ENCODING_SCHEMA_VERSION,
)
from src.encoding.common import (
    SourceMetadata,
    atomic_write_json,
    inspect_csv,
    read_json,
    sha256_file,
    signature_digest,
    utc_now_text,
)

from .constants import (
    CASE_READOUT,
    CASE_FEATURE_COLUMNS,
    GRAPH_SCHEMA_VERSION,
    INDEX_ARRAY_SPECS,
    ROLE_TO_ID,
)

GLOBAL_EMBEDDING_SPECS = {
    "drug_text": ("global", "drug_text_embeddings.npy", 4096, "drug_vocab"),
    "smiles": ("global", "smiles_embeddings.npy", 768, "smiles_vocab"),
    "indication": ("global", "indication_embeddings.npy", 4096, "indication_vocab"),
}

COMPACT_TEXT_SPECS = {
    "demographic": ("demographic_vocab.csv", "case", "demographic_id.npy"),
    "regimen": ("regimen_vocab.csv", "drug_context", "regimen_id.npy"),
}


@dataclass(frozen=True)
class AnnualInputPaths:
    case: Path
    drug_context: Path
    drug_context_index: Path
    drug_indication_index: Path
    case_label_index: Path
    case_structural_features: Path
    drug_vocab: Path
    smiles_vocab: Path
    indication_vocab: Path
    label_pt: Path

    def items(self) -> Iterable[Tuple[str, Path]]:
        for name in self.__dataclass_fields__:
            yield name, getattr(self, name)


def discover_years(root: Path | DatasetPaths, requested: Optional[Sequence[int]]) -> List[int]:
    available = as_dataset_paths(root).years()
    if requested is None or len(requested) == 0:
        return available
    years = list(dict.fromkeys(int(year) for year in requested))
    missing = sorted(set(years) - set(available))
    if missing:
        raise FileNotFoundError("Annual cleaned-data directory not found: %s" % missing)
    return years


def annual_input_paths(root: Path | DatasetPaths, year: int) -> AnnualInputPaths:
    inputs = as_dataset_paths(root)
    tables = inputs.year_dir(year)
    indexes = inputs.year_dir(year, indexed=True)
    return AnnualInputPaths(
        case=tables / "case.csv",
        drug_context=tables / "drug_context.csv",
        drug_context_index=indexes / "drug_context_index.csv",
        drug_indication_index=indexes / "drug_indication_index.csv",
        case_label_index=indexes / ("case_label_truth_index.csv" if inputs.quarter else "case_label_index.csv"),
        case_structural_features=indexes / "case_structural_features.csv",
        drug_vocab=inputs.vocab / "drug_vocab.csv",
        smiles_vocab=inputs.vocab / "smiles_vocab.csv",
        indication_vocab=inputs.vocab / "indication_vocab.csv",
        label_pt=inputs.label_file,
    )





def _metadata_equal(actual: Dict[str, Any], expected: SourceMetadata) -> bool:
    return (
        int(actual.get("rows", -1)) == expected.rows
        and int(actual.get("size", -1)) == expected.size
        and str(actual.get("sha256", "")) == expected.sha256
    )


def _companion_path(path: Path, suffix: str) -> Path:
    return path.with_name(path.stem + suffix)


def _validate_embedding_artifact(
    embedding_path: Path,
    target: str,
    year: Optional[int],
    dimension: int,
    source: SourceMetadata,
) -> Dict[str, Any]:
    manifest_path = _companion_path(embedding_path, ".manifest.json")
    unfinished = [
        _companion_path(embedding_path, ".partial.npy"),
        _companion_path(embedding_path, ".checkpoint.json"),
        _companion_path(embedding_path, ".pending_manifest.json"),
    ]
    residual = [str(path) for path in unfinished if path.exists()]
    if residual:
        raise ValueError("Incomplete embedding file found: %s" % residual)
    if not embedding_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError("Final embedding or manifest not found: %s" % embedding_path)

    manifest = read_json(manifest_path)
    signature = manifest.get("signature", {})
    if manifest.get("signature_sha256") != signature_digest(signature):
        raise ValueError("Embedding manifest signature digest mismatch: %s" % embedding_path)
    if signature.get("target") != target or signature.get("year") != year:
        raise ValueError("Embedding target or year mismatch: %s" % embedding_path)
    if signature.get("encoding", {}).get("limit") is not None:
        raise ValueError("Production graph construction must not use limited smoke embeddings: %s" % embedding_path)
    if not _metadata_equal(signature.get("source", {}), source):
        raise ValueError("Embedding source file identity mismatch: %s" % embedding_path)
    if signature.get("alignment_source") is not None:
        raise ValueError(f"Unexpected alignment source in global vocabulary encoding: {embedding_path}")

    file_record = manifest.get("files", {}).get("embeddings", {})
    expected_shape = (source.rows, dimension)
    if tuple(file_record.get("shape", ())) != expected_shape:
        raise ValueError("Invalid embedding manifest shape: %s" % embedding_path)
    if file_record.get("dtype") != "float16":
        raise ValueError("Embedding manifest dtype is not float16: %s" % embedding_path)
    if len(str(file_record.get("sha256", ""))) != 64:
        raise ValueError("Embedding manifest lacks a file SHA-256: %s" % embedding_path)
    if int(file_record.get("size", -1)) != embedding_path.stat().st_size:
        raise ValueError("Embedding file size differs from the manifest: %s" % embedding_path)
    array = np.load(embedding_path, mmap_mode="r")
    if array.shape != expected_shape or array.dtype != np.float16:
        raise ValueError("Invalid actual embedding shape or dtype: %s" % embedding_path)
    mmap_handle = getattr(array, "_mmap", None)
    if mmap_handle is not None:
        mmap_handle.close()
    return {
        "path": str(embedding_path.resolve()),
        "manifest_path": str(manifest_path.resolve()),
        "signature_sha256": str(manifest.get("signature_sha256", "")),
        "file_sha256": str(file_record.get("sha256", "")),
        "size": int(file_record.get("size", -1)),
        "shape": list(expected_shape),
        "dtype": "float16",
    }


def _validate_compact_text_index(
    embedding_root: Path,
    target: str,
    year: int,
    annual_source: SourceMetadata,
    vocab_source: SourceMetadata,
) -> Dict[str, Any]:
    """Validate unique-text indexes and annual row mappings to global embedding IDs."""

    _, _, annual_filename = COMPACT_TEXT_SPECS[target]
    global_dir = embedding_root / "global"
    manifest_path = global_dir / (target + "_index.manifest.json")
    annual_path = embedding_root / str(year) / annual_filename
    if not manifest_path.is_file() or not annual_path.is_file():
        raise FileNotFoundError("Unique-text index manifest or annual IDs not found: %s, %s" % (manifest_path, annual_path))
    partial_path = annual_path.with_name(annual_path.stem + ".partial.npy")
    if partial_path.exists():
        raise ValueError("Incomplete annual text IDs found: %s" % partial_path)

    manifest = read_json(manifest_path)
    if int(manifest.get("schema_version", -1)) != ENCODING_SCHEMA_VERSION:
        raise ValueError("Incompatible unique-text index manifest version: %s" % target)
    signature = manifest.get("signature", {})
    if manifest.get("signature_sha256") != signature_digest(signature):
        raise ValueError("Unique-text index manifest signature digest mismatch: %s" % target)
    if signature.get("target") != target + "_index":
        raise ValueError("Unique-text index target mismatch: %s" % target)
    if signature.get("limit") is not None:
        raise ValueError("Production graph construction must not use limited text indexes: %s" % target)
    if year not in [int(value) for value in signature.get("years", [])]:
        raise ValueError("Unique-text index does not include year %s: %s" % (year, target))

    source_records = {
        int(record.get("year", -1)): record
        for record in signature.get("sources", [])
        if isinstance(record, dict)
    }
    source_record = source_records.get(year, {})
    if (
        not _metadata_equal(source_record, annual_source)
        or int(source_record.get("selected_rows", -1)) != annual_source.rows
    ):
        raise ValueError("Annual text ID source identity mismatch: %s:%s" % (target, year))

    files = manifest.get("files", {})
    vocab_record = files.get("vocab", {})
    if (
        int(vocab_record.get("size", -1)) != vocab_source.size
        or vocab_record.get("sha256") != vocab_source.sha256
    ):
        raise ValueError("Unique-text vocabulary identity mismatch: %s" % target)
    annual_record = files.get(str(year), {})
    if annual_record.get("dtype") != "int32" or annual_record.get("shape") != [annual_source.rows]:
        raise ValueError("Invalid annual text ID manifest shape or dtype: %s:%s" % (target, year))
    if int(annual_record.get("size", -1)) != annual_path.stat().st_size:
        raise ValueError("Invalid annual text ID file size: %s" % annual_path)
    if sha256_file(annual_path) != annual_record.get("sha256"):
        raise ValueError("Annual text ID file SHA-256 mismatch: %s" % annual_path)

    array = np.load(annual_path, mmap_mode="r")
    if array.shape != (annual_source.rows,) or array.dtype != np.int32:
        raise ValueError("Invalid actual annual text ID shape or dtype: %s" % annual_path)
    minimum = int(array.min()) if array.size else 0
    maximum = int(array.max()) if array.size else -1
    if target == "demographic" and minimum < 0:
        raise ValueError("Demographic IDs must not be negative: %s" % annual_path)
    if target == "regimen" and minimum < -1:
        raise ValueError("Regimen IDs must not be less than -1: %s" % annual_path)
    if maximum >= vocab_source.rows:
        raise ValueError("Annual text IDs exceed the global vocabulary range: %s" % annual_path)
    mmap_handle = getattr(array, "_mmap", None)
    if mmap_handle is not None:
        mmap_handle.close()
    return {
        "path": str(annual_path.resolve()),
        "index_manifest_path": str(manifest_path.resolve()),
        "index_signature_sha256": str(manifest.get("signature_sha256", "")),
        "file_sha256": str(annual_record.get("sha256", "")),
        "size": int(annual_record.get("size", -1)),
        "shape": [annual_source.rows],
        "dtype": "int32",
    }


def inspect_graph_inputs(
    root: Path | DatasetPaths,
    embedding_root: Path,
    year: int,
    cache: Optional[MutableMapping[Path, SourceMetadata]] = None,
) -> Tuple[AnnualInputPaths, Dict[str, SourceMetadata], Dict[str, Dict[str, Any]]]:
    paths = annual_input_paths(root, year)
    metadata: Dict[str, SourceMetadata] = {}
    cache = cache if cache is not None else {}
    for name, path in paths.items():
        resolved = path.resolve()
        if resolved not in cache:
            cache[resolved] = inspect_csv(resolved)
        metadata[name] = cache[resolved]

    if metadata["case"].rows != metadata["case_structural_features"].rows:
        raise ValueError("case.csv and case_structural_features.csv have different total row counts")
    if metadata["drug_context"].rows != metadata["drug_context_index"].rows:
        raise ValueError("drug_context.csv and drug_context_index.csv have different total row counts")

    artifacts: Dict[str, Dict[str, Any]] = {}
    for target, (_, filename, dimension, source_name) in GLOBAL_EMBEDDING_SPECS.items():
        artifacts[target] = _validate_embedding_artifact(
            embedding_root / "global" / filename,
            target=target,
            year=None,
            dimension=dimension,
            source=metadata[source_name],
        )

    for target, (vocab_filename, source_name, _) in COMPACT_TEXT_SPECS.items():
        vocab_path = embedding_root / "global" / vocab_filename
        resolved = vocab_path.resolve()
        if resolved not in cache:
            cache[resolved] = inspect_csv(resolved)
        vocab_source = cache[resolved]
        metadata[target + "_vocab"] = vocab_source
        artifacts[target] = _validate_embedding_artifact(
            embedding_root / "global" / (target + "_embeddings.npy"),
            target=target,
            year=None,
            dimension=4096,
            source=vocab_source,
        )
        artifacts[target + "_id"] = _validate_compact_text_index(
            embedding_root=embedding_root,
            target=target,
            year=year,
            annual_source=metadata[source_name],
            vocab_source=vocab_source,
        )
    return paths, metadata, artifacts


def build_signature(
    year: int,
    metadata: Dict[str, SourceMetadata],
    artifacts: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    return {
        "schema_version": GRAPH_SCHEMA_VERSION,
        "year": year,
        "limit": None,
        "topologies": [CASE_READOUT],
        "sources": {name: asdict(value) for name, value in metadata.items()},
        "embeddings": artifacts,
    }


def _load_cases(paths: AnnualInputPaths) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    cases = pd.read_csv(
        paths.case,
        usecols=["PRIMARYID", "CASEID"],
        dtype={"PRIMARYID": "int64", "CASEID": "int64"},
        encoding="utf-8-sig",
    )
    structure_columns = [
        "case_row_id",
        "PRIMARYID",
        "CASEID",
        "drug_count",
        *CASE_FEATURE_COLUMNS,
    ]
    structure = pd.read_csv(
        paths.case_structural_features,
        usecols=structure_columns,
        dtype={column: "int64" for column in structure_columns},
        encoding="utf-8-sig",
    )
    if cases.empty or len(cases) != len(structure):
        raise ValueError("case.csv and case structural features have different row counts")
    expected_rows = np.arange(len(cases), dtype=np.int64)
    if not np.array_equal(structure["case_row_id"].to_numpy(), expected_rows):
        raise ValueError("case_row_id is not consecutive from zero in physical row order")
    for key in ("PRIMARYID", "CASEID"):
        if not np.array_equal(cases[key].to_numpy(), structure[key].to_numpy()):
            raise ValueError("Case structural features differ from case.csv in %s order" % key)
    if bool(cases["PRIMARYID"].duplicated().any()):
        raise ValueError("PRIMARYID is not unique in case.csv")
    count_columns = ["drug_count", *CASE_FEATURE_COLUMNS]
    if bool((structure[count_columns] < 0).any().any()):
        raise ValueError("Case structural statistics contain negative values")
    role_total = structure[["ps_count", "ss_count", "i_count", "c_count"]].sum(axis=1)
    if not np.array_equal(role_total.to_numpy(), structure["drug_count"].to_numpy()):
        raise ValueError("drug_count differs from the sum of PS/SS/I/C counts")
    if bool((structure["drug_count"] == 0).any()):
        raise ValueError("A case has no drugs")
    features = structure[list(CASE_FEATURE_COLUMNS)].to_numpy(dtype=np.float32)
    counts = structure["drug_count"].to_numpy(dtype=np.int64)
    return cases, counts, features


def _read_drug_arrays(
    paths: AnnualInputPaths,
    embedding_root: Path,
    year: int,
    cases: pd.DataFrame,
    drug_counts: np.ndarray,
    chunk_size: int,
) -> Dict[str, np.ndarray]:
    drug_ptr = np.zeros(len(cases) + 1, dtype=np.int64)
    drug_ptr[1:] = np.cumsum(drug_counts, dtype=np.int64)
    total = int(drug_ptr[-1])
    result = {
        "drug_ptr": drug_ptr,
        "drug_seq": np.empty(total, dtype=np.int64),
        "drug_text_id": np.empty(total, dtype=np.int64),
        "smiles_id": np.empty(total, dtype=np.int64),
        "role_id": np.empty(total, dtype=np.uint8),
    }
    source_reader = pd.read_csv(
        paths.drug_context,
        usecols=["PRIMARYID", "CASEID", "drug_seq", "role_cod"],
        dtype={
            "PRIMARYID": "int64",
            "CASEID": "int64",
            "drug_seq": "int64",
            "role_cod": "string",
        },
        chunksize=chunk_size,
        keep_default_na=False,
        encoding="utf-8-sig",
    )
    index_reader = pd.read_csv(
        paths.drug_context_index,
        usecols=["PRIMARYID", "CASEID", "drug_seq", "drug_text_id", "smiles_id"],
        dtype={
            "PRIMARYID": "int64",
            "CASEID": "int64",
            "drug_seq": "int64",
            "drug_text_id": "int64",
            "smiles_id": "string",
        },
        chunksize=chunk_size,
        keep_default_na=False,
        encoding="utf-8-sig",
    )
    primaryids = cases["PRIMARYID"].to_numpy(dtype=np.int64, copy=False)
    caseids = cases["CASEID"].to_numpy(dtype=np.int64, copy=False)
    offset = 0
    previous_primaryid: Optional[int] = None
    previous_drug_seq: Optional[int] = None
    try:
        for source_chunk, index_chunk in zip_longest(source_reader, index_reader):
            if source_chunk is None or index_chunk is None:
                raise ValueError("drug_context.csv and drug_context_index.csv have different row counts")
            if offset >= total:
                break
            take = min(len(source_chunk), total - offset)
            source_chunk = source_chunk.iloc[:take]
            index_chunk = index_chunk.iloc[:take]
            for key in ("PRIMARYID", "CASEID", "drug_seq"):
                if not np.array_equal(source_chunk[key].to_numpy(), index_chunk[key].to_numpy()):
                    raise ValueError("Drug context and index are misaligned in %s" % key)

            absolute_rows = np.arange(offset, offset + take, dtype=np.int64)
            case_rows = np.searchsorted(drug_ptr[1:], absolute_rows, side="right")
            if not np.array_equal(source_chunk["PRIMARYID"].to_numpy(), primaryids[case_rows]):
                raise ValueError("Drug records are not contiguous in case.csv case order")
            if not np.array_equal(source_chunk["CASEID"].to_numpy(), caseids[case_rows]):
                raise ValueError("Drug record CASEID differs from case.csv")

            seq = source_chunk["drug_seq"].to_numpy(dtype=np.int64, copy=False)
            pid = source_chunk["PRIMARYID"].to_numpy(dtype=np.int64, copy=False)
            if previous_primaryid == int(pid[0]) and int(seq[0]) <= int(previous_drug_seq):
                raise ValueError("Within-case drug_seq values are duplicated or not increasing")
            if len(seq) > 1:
                invalid = (pid[1:] == pid[:-1]) & (seq[1:] <= seq[:-1])
                if bool(invalid.any()):
                    raise ValueError("Within-case drug_seq values are duplicated or not increasing")
            previous_primaryid = int(pid[-1])
            previous_drug_seq = int(seq[-1])

            roles = source_chunk["role_cod"].astype(str)
            role_ids = roles.map(ROLE_TO_ID)
            if bool(role_ids.isna().any()):
                bad = sorted(roles[role_ids.isna()].unique().tolist())
                raise ValueError("DN or unknown role_cod found: %s" % bad)
            smiles = pd.to_numeric(index_chunk["smiles_id"], errors="coerce").fillna(-1)
            end = offset + take
            result["drug_seq"][offset:end] = seq
            result["drug_text_id"][offset:end] = index_chunk["drug_text_id"].to_numpy(
                dtype=np.int64, copy=False
            )
            result["smiles_id"][offset:end] = smiles.to_numpy(dtype=np.int64)
            result["role_id"][offset:end] = role_ids.to_numpy(dtype=np.uint8)
            offset = end
    finally:
        source_reader.close()
        index_reader.close()
    if offset != total:
        raise ValueError("Drug record count differs from case structural statistics")

    regimen_ids = np.load(embedding_root / str(year) / "regimen_id.npy", mmap_mode="r")
    result["regimen_id"] = np.asarray(regimen_ids[:total], dtype=np.int32).copy()
    result["regimen_present"] = result["regimen_id"] >= 0
    mmap_handle = getattr(regimen_ids, "_mmap", None)
    if mmap_handle is not None:
        mmap_handle.close()
    return result


def _validate_drug_statistics(drug_arrays: Dict[str, np.ndarray], case_features: np.ndarray) -> None:
    ptr = drug_arrays["drug_ptr"]
    role_id = drug_arrays["role_id"]
    present = drug_arrays["regimen_present"]
    expected = case_features[:, :4].astype(np.int64)
    for role in range(4):
        actual = np.add.reduceat((role_id == role).astype(np.int64), ptr[:-1])
        if not np.array_equal(actual, expected[:, role]):
            raise ValueError("Role counts differ from case_structural_features.csv")
    regimen_counts = np.add.reduceat(present.astype(np.int64), ptr[:-1])
    if not np.array_equal(regimen_counts, case_features[:, 4].astype(np.int64)):
        raise ValueError("Regimen presence mask differs from structural statistics")





def _iter_complete_relation_groups(path, usecols, dtypes, cases, chunk_size, source_name):
    """Retain the last case of each chunk so its relations remain intact across CSV chunks."""
    case_index = pd.Index(cases["PRIMARYID"].to_numpy())
    caseids = cases["CASEID"].to_numpy()
    previous = -1
    pending = None
    with pd.read_csv(
        path, usecols=usecols, dtype=dtypes, chunksize=chunk_size,
        keep_default_na=False, encoding="utf-8-sig",
    ) as reader:
        for chunk in reader:
            if pending is not None:
                chunk = pd.concat([pending, chunk], ignore_index=True)
            if chunk.empty:
                continue
            rows = case_index.get_indexer(chunk["PRIMARYID"])
            if np.any(rows < 0):
                raise ValueError(f"{source_name} contains an unknown PRIMARYID")
            if rows[0] < previous or np.any(np.diff(rows) < 0):
                raise ValueError(f"{source_name} is not arranged in case.csv case order")
            if not np.array_equal(chunk["CASEID"], caseids[rows]):
                raise ValueError(f"{source_name} has a CASEID inconsistent with case.csv")
            chunk["case_row"] = rows
            last = rows == rows[-1]
            complete, pending = chunk.loc[~last].copy(), chunk.loc[last].copy()
            if len(complete):
                previous = int(complete["case_row"].iloc[-1])
                yield complete
    if pending is not None and len(pending):
        yield pending


def _build_indication_arrays(
    paths: AnnualInputPaths,
    cases: pd.DataFrame,
    drug_arrays: Dict[str, np.ndarray],
    case_features: np.ndarray,
    indication_limit: int,
    relation_rows: int,
    chunk_size: int,
) -> Dict[str, np.ndarray]:
    drug_ptr = drug_arrays["drug_ptr"]
    expected_nodes = case_features[:, 5].astype(np.int64)
    indication_ptr = np.zeros(len(cases) + 1, dtype=np.int64)
    indication_ptr[1:] = np.cumsum(expected_nodes, dtype=np.int64)
    indication_id = np.empty(int(indication_ptr[-1]), dtype=np.int64)
    actual_nodes = np.zeros(len(cases), dtype=np.int64)
    edge_counts = np.zeros(len(cases), dtype=np.int64)
    assigned_cases = np.zeros(len(cases), dtype=np.bool_)
    edge_source = np.empty(relation_rows, dtype=np.int64)
    edge_target = np.empty(relation_rows, dtype=np.int64)
    edge_offset = 0

    groups = _iter_complete_relation_groups(
        paths.drug_indication_index,
        usecols=["PRIMARYID", "CASEID", "drug_seq", "indication_id"],
        dtypes={
            "PRIMARYID": "int64",
            "CASEID": "int64",
            "drug_seq": "int64",
            "indication_id": "int64",
        },
        cases=cases,
        chunk_size=chunk_size,
        source_name="drug_indication_index.csv",
    )
    for frame in groups:
        if bool((frame["indication_id"] < 0).any()) or bool(
            (frame["indication_id"] >= indication_limit).any()
        ):
            raise ValueError("indication_id is out of bounds")
        case_rows = frame["case_row"].to_numpy(dtype=np.int64, copy=False)
        unique_cases = np.unique(case_rows)
        if bool(assigned_cases[unique_cases].any()):
            raise ValueError("Drug-indication case records are not contiguous")
        assigned_cases[unique_cases] = True

        first_case = int(unique_cases[0])
        last_case = int(unique_cases[-1])
        local_counts = np.diff(drug_ptr[first_case : last_case + 2])
        drug_case_rows = np.repeat(np.arange(first_case, last_case + 1, dtype=np.int64), local_counts)
        drug_start = int(drug_ptr[first_case])
        drug_end = int(drug_ptr[last_case + 1])
        drug_map = pd.DataFrame(
            {
                "case_row": drug_case_rows,
                "drug_seq": drug_arrays["drug_seq"][drug_start:drug_end],
                "drug_global_id": np.arange(drug_start, drug_end, dtype=np.int64),
            }
        )
        frame = frame.merge(
            drug_map,
            on=["case_row", "drug_seq"],
            how="left",
            validate="many_to_one",
            sort=False,
        )
        if bool(frame["drug_global_id"].isna().any()):
            raise ValueError("Drug-indication relation references a drug_seq absent from the case")
        frame["drug_global_id"] = frame["drug_global_id"].astype("int64")
        if bool(frame.duplicated(["case_row", "drug_global_id", "indication_id"]).any()):
            raise ValueError("Duplicate drug-indication edge found")

        nodes = frame.drop_duplicates(["case_row", "indication_id"], keep="first").copy()
        nodes["local_indication"] = nodes.groupby("case_row", sort=False).cumcount()
        node_case_rows = nodes["case_row"].to_numpy(dtype=np.int64, copy=False)
        np.add.at(actual_nodes, node_case_rows, 1)
        node_positions = indication_ptr[node_case_rows] + nodes["local_indication"].to_numpy(dtype=np.int64)
        indication_id[node_positions] = nodes["indication_id"].to_numpy(dtype=np.int64, copy=False)

        frame = frame.merge(
            nodes[["case_row", "indication_id", "local_indication"]],
            on=["case_row", "indication_id"],
            how="left",
            validate="many_to_one",
            sort=False,
        )
        case_rows = frame["case_row"].to_numpy(dtype=np.int64, copy=False)
        local_drug = frame["drug_global_id"].to_numpy(dtype=np.int64) - drug_ptr[case_rows]
        local_indication = frame["local_indication"].to_numpy(dtype=np.int64)
        np.add.at(edge_counts, case_rows, 1)
        next_offset = edge_offset + len(frame)
        if next_offset > relation_rows:
            raise ValueError("Parsed drug-indication relation count exceeds source records")
        edge_source[edge_offset:next_offset] = local_drug
        edge_target[edge_offset:next_offset] = local_indication
        edge_offset = next_offset

    if not np.array_equal(actual_nodes, expected_nodes):
        raise ValueError("Unique indication count differs from case structural statistics")
    if edge_offset != relation_rows:
        raise ValueError("Parsed drug-indication relation count differs from the source file")
    edge_ptr = np.zeros(len(cases) + 1, dtype=np.int64)
    edge_ptr[1:] = np.cumsum(edge_counts, dtype=np.int64)
    return {
        "indication_ptr": indication_ptr,
        "indication_id": indication_id,
        "drug_indication_ptr": edge_ptr,
        "drug_indication_src": edge_source,
        "drug_indication_dst": edge_target,
    }


def _build_label_arrays(paths, cases, label_limit, relation_rows, chunk_size):
    counts = np.zeros(len(cases), dtype=np.int64)
    labels = np.empty(relation_rows, dtype=np.int64)
    offset = 0
    columns = ["PRIMARYID", "CASEID", "label_pt_id"]
    for frame in _iter_complete_relation_groups(
        paths.case_label_index, columns, {key: "int64" for key in columns},
        cases, chunk_size, paths.case_label_index.name,
    ):
        values = frame["label_pt_id"].to_numpy(dtype=np.int64, copy=False)
        if np.any(values < 0) or np.any(values >= label_limit):
            raise ValueError("label_pt_id is out of bounds")
        if frame.duplicated(["case_row", "label_pt_id"]).any():
            raise ValueError("Duplicate case-ADR label found")
        rows = frame["case_row"].to_numpy()
        if np.any(counts[np.unique(rows)]):
            raise ValueError("Case-ADR label records are not contiguous by case")
        np.add.at(counts, rows, 1)
        end = offset + len(values)
        if end > relation_rows:
            raise ValueError("Parsed case-ADR label count exceeds source records")
        labels[offset:end] = values
        offset = end
    if offset != relation_rows or np.any(counts == 0):
        raise ValueError("Label record count differs or a case has no ADR labels")
    return {"label_ptr": np.r_[0, np.cumsum(counts)], "label_pt_id": labels}


def _validate_id_ranges(arrays, metadata):
    for name, vocab, minimum in (
        ("demographic_id", "demographic_vocab", 0),
        ("drug_text_id", "drug_vocab", 0),
        ("smiles_id", "smiles_vocab", -1),
        ("regimen_id", "regimen_vocab", -1),
    ):
        if np.any(arrays[name] < minimum) or np.any(arrays[name] >= metadata[vocab].rows):
            raise ValueError(f"{name} is out of bounds")
    if not np.array_equal(arrays["regimen_present"], arrays["regimen_id"] >= 0):
        raise ValueError("regimen_present differs from regimen_id")


def _save_arrays(directory: Path, arrays: Dict[str, np.ndarray]) -> Dict[str, Any]:
    records: Dict[str, Any] = {}
    for name, expected_dtype in INDEX_ARRAY_SPECS.items():
        if name not in arrays:
            raise KeyError("Index array not found: %s" % name)
        array = np.asarray(arrays[name])
        if array.dtype != np.dtype(expected_dtype):
            array = array.astype(expected_dtype)
        path = directory / (name + ".npy")
        np.save(path, array, allow_pickle=False)
        records[name] = {
            "path": path.name,
            "shape": list(array.shape),
            "dtype": str(array.dtype),
            "size": path.stat().st_size,
            "sha256": sha256_file(path),
        }
    return records


def validate_year_output(
    output_dir: Path,
    signature: Dict[str, Any],
    verify_hashes: bool = True,
) -> Dict[str, Any]:
    manifest_path = output_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError("Graph-index manifest not found: %s" % manifest_path)
    manifest = read_json(manifest_path)
    if manifest.get("signature") != signature:
        raise ValueError("Graph index differs from the current input or embedding signature: %s" % output_dir)
    if manifest.get("signature_sha256") != signature_digest(signature):
        raise ValueError("Graph-index signature_sha256 mismatch: %s" % output_dir)
    files = manifest.get("files", {})
    for name, dtype in INDEX_ARRAY_SPECS.items():
        record = files.get(name)
        if not isinstance(record, dict):
            raise ValueError("Manifest lacks index array: %s" % name)
        path = output_dir / record.get("path", "")
        if not path.is_file() or path.stat().st_size != int(record.get("size", -1)):
            raise ValueError("Index file is missing or has an invalid size: %s" % path)
        array = np.load(path, mmap_mode="r")
        if list(array.shape) != record.get("shape") or array.dtype != np.dtype(dtype):
            raise ValueError("Index array has an invalid shape or dtype: %s" % path)
        mmap_handle = getattr(array, "_mmap", None)
        if mmap_handle is not None:
            mmap_handle.close()
        if verify_hashes and sha256_file(path) != record.get("sha256"):
            raise ValueError("Index array SHA-256 mismatch: %s" % path)
    return manifest


def build_year_index(root, embedding_root, output_root, year, chunk_size=250000,
                     validate_only=False, metadata_cache=None):
    """Build complete annual indexes, reusing existing outputs after validation."""
    paths, metadata, artifacts = inspect_graph_inputs(root, embedding_root, year, cache=metadata_cache)
    signature = build_signature(year, metadata, artifacts)
    output_dir = output_root / str(year)
    if validate_only or output_dir.exists():
        manifest = validate_year_output(output_dir, signature)
        return {"year": year, "status": "Validation passed", **manifest["statistics"]}
    partial_dir = output_root / f"{year}.partial"
    if partial_dir.exists():
        shutil.rmtree(partial_dir)
    partial_dir.mkdir(parents=True)

    cases, drug_counts, features = _load_cases(paths)
    demographic = np.load(embedding_root / str(year) / "demographic_id.npy")
    drugs = _read_drug_arrays(paths, embedding_root, year, cases, drug_counts, chunk_size)
    _validate_drug_statistics(drugs, features)
    arrays = {
        "primaryid": cases["PRIMARYID"].to_numpy(dtype=np.int64, copy=True),
        "caseid": cases["CASEID"].to_numpy(dtype=np.int64, copy=True),
        "case_features": features,
        "demographic_id": demographic,
        **drugs,
        **_build_indication_arrays(paths, cases, drugs, features, metadata["indication_vocab"].rows,
                                  metadata["drug_indication_index"].rows, chunk_size),
        **_build_label_arrays(paths, cases, metadata["label_pt"].rows,
                             metadata["case_label_index"].rows, chunk_size),
    }
    _validate_id_ranges(arrays, metadata)
    statistics = {
        "cases": len(cases), "drugs": int(arrays["drug_ptr"][-1]),
        "regimens": int(arrays["drug_ptr"][-1]), "indications": int(arrays["indication_ptr"][-1]),
        "drug_indication_edges": int(arrays["drug_indication_ptr"][-1]),
        "labels": int(arrays["label_ptr"][-1]), "label_classes": metadata["label_pt"].rows,
    }
    atomic_write_json(partial_dir / "manifest.json", {
        "schema_version": GRAPH_SCHEMA_VERSION, "created_at": utc_now_text(),
        "signature": signature, "signature_sha256": signature_digest(signature),
        "files": _save_arrays(partial_dir, arrays), "statistics": statistics,
        "case_feature_columns": list(CASE_FEATURE_COLUMNS), "topologies": [CASE_READOUT],
    })
    validate_year_output(partial_dir, signature)
    os.replace(partial_dir, output_dir)
    return {"year": year, "status": "Build completed", **statistics}

