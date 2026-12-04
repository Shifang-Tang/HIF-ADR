from __future__ import annotations

import csv
import os
from array import array
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from tqdm.auto import tqdm

from src.settings import DatasetPaths, as_dataset_paths

from .common import (
    SCHEMA_VERSION,
    atomic_write_json,
    encoding_code_fingerprint,
    inspect_csv,
    is_nan_literal,
    read_json,
    sha256_file,
    signature_digest,
    utc_now_text,
)

TEXT_INDEX_SPECS: Dict[str, Dict[str, str]] = {
    "demographic": {
        "source_name": "case.csv",
        "text_column": "Demographic",
        "id_column": "demographic_id",
        "vocab_name": "demographic_vocab.csv",
    },
    "regimen": {
        "source_name": "drug_context.csv",
        "text_column": "Regimens",
        "id_column": "regimen_id",
        "vocab_name": "regimen_vocab.csv",
    },
}


def _partial_path(path: Path) -> Path:
    return path.with_name(path.stem + ".partial" + path.suffix)


def _manifest_path(output_root: Path, target: str) -> Path:
    return output_root / "global" / (target + "_index.manifest.json")


def _vocab_path(output_root: Path, target: str) -> Path:
    return output_root / "global" / TEXT_INDEX_SPECS[target]["vocab_name"]


def _annual_id_path(output_root: Path, year: int, target: str) -> Path:
    return output_root / str(year) / (TEXT_INDEX_SPECS[target]["id_column"] + ".npy")


def _owned_paths(output_root: Path, target: str, years: Sequence[int]) -> Iterable[Path]:
    manifest = _manifest_path(output_root, target)
    vocab = _vocab_path(output_root, target)
    yield manifest
    yield manifest.with_name(manifest.name + ".tmp")
    yield vocab
    yield _partial_path(vocab)
    for year in years:
        annual = _annual_id_path(output_root, year, target)
        yield annual
        yield _partial_path(annual)


def _source_signature(
    root: DatasetPaths,
    target: str,
    years: Sequence[int],
    limit: Optional[int],
) -> Tuple[Dict[str, Any], Dict[int, int]]:
    spec = TEXT_INDEX_SPECS[target]
    sources: List[Dict[str, Any]] = []
    selected_rows: Dict[int, int] = {}
    for year in years:
        path = root.year_dir(year) / spec["source_name"]
        metadata = inspect_csv(path)
        rows = metadata.rows if limit is None else min(metadata.rows, limit)
        if rows <= 0:
            raise ValueError("%s year %s has no rows to process" % (year, target))
        selected_rows[year] = rows
        record = asdict(metadata)
        record["year"] = year
        record["selected_rows"] = rows
        sources.append(record)
    signature = {
        "schema_version": SCHEMA_VERSION,
        "target": target + "_index",
        "years": list(years),
        "limit": limit,
        "assignment": "Assign zero-based IDs by first occurrence in ascending year and annual CSV physical row order",
        "missing_rule": "Use ID -1 when the entire Regimens field is NaN" if target == "regimen" else "Literal NaN is not allowed",
        "id_dtype": "int32",
        "source_name": spec["source_name"],
        "text_column": spec["text_column"],
        "id_column": spec["id_column"],
        "sources": sources,
        "code_sha256": encoding_code_fingerprint(),
    }
    return signature, selected_rows


def _read_text_chunks(
    path: Path,
    column: str,
    rows: int,
    chunk_size: int,
) -> Iterable[Any]:
    import pandas as pd

    completed = 0
    reader = pd.read_csv(
        path,
        usecols=[column],
        dtype={column: str},
        chunksize=chunk_size,
        encoding="utf-8-sig",
        keep_default_na=False,
        na_filter=False,
    )
    try:
        for chunk in reader:
            remaining = rows - completed
            if remaining <= 0:
                break
            if len(chunk) > remaining:
                chunk = chunk.iloc[:remaining]
            completed += len(chunk)
            yield chunk
    finally:
        reader.close()
    if completed != rows:
        raise ValueError("%s read %s rows; expected %s rows" % (path, completed, rows))


def _assign_chunk(
    values: np.ndarray,
    target: str,
    text_to_id: Dict[str, int],
    texts: List[str],
    counts: array,
) -> Tuple[np.ndarray, int]:
    import pandas as pd

    missing = np.fromiter(
        (is_nan_literal(value) for value in values),
        dtype=np.bool_,
        count=len(values),
    )
    if target == "demographic" and bool(missing.any()):
        raise ValueError("Demographic contains a disallowed literal NaN text value")

    result = np.full(len(values), -1, dtype=np.int32)
    present_positions = np.flatnonzero(~missing)
    if not len(present_positions):
        return result, int(missing.sum())

    present_values = values[present_positions]
    local_codes, local_texts = pd.factorize(
        present_values,
        sort=False,
        use_na_sentinel=False,
    )
    local_counts = np.bincount(local_codes, minlength=len(local_texts))
    local_to_global = np.empty(len(local_texts), dtype=np.int32)
    for local_id, raw_text in enumerate(local_texts.tolist()):
        text = str(raw_text)
        global_id = text_to_id.get(text)
        if global_id is None:
            global_id = len(texts)
            if global_id > np.iinfo(np.int32).max:
                raise OverflowError("Unique-text count exceeds the int32 index range")
            text_to_id[text] = global_id
            texts.append(text)
            counts.append(0)
        counts[global_id] += int(local_counts[local_id])
        local_to_global[local_id] = global_id
    result[present_positions] = local_to_global[local_codes]
    return result, int(missing.sum())


def _write_vocab(path: Path, target: str, texts: Sequence[str], counts: Sequence[int]) -> None:
    spec = TEXT_INDEX_SPECS[target]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([spec["id_column"], spec["text_column"], "report_count"])
        for text_id, (text, count) in enumerate(zip(texts, counts)):
            writer.writerow([text_id, text, int(count)])


def _file_record(
    path: Path, dtype: Optional[str] = None, shape: Optional[Sequence[int]] = None
) -> Dict[str, Any]:
    record: Dict[str, Any] = {
        "path": str(path.resolve()),
        "sha256": sha256_file(path),
        "size": path.stat().st_size,
        "mtime_ns": path.stat().st_mtime_ns,
    }
    if dtype is not None:
        record["dtype"] = dtype
    if shape is not None:
        record["shape"] = list(shape)
    return record


def _remove_paths(paths: Iterable[Path]) -> None:
    for path in paths:
        if path.is_file():
            path.unlink()


def build_text_index(
    root: Path | DatasetPaths,
    output_root: Path,
    target: str,
    years: Sequence[int],
    limit: Optional[int],
    chunk_size: int,
    resume: bool,
    overwrite: bool,
) -> Dict[str, Any]:
    """Build a cross-year unique-text vocabulary and map annual rows to global IDs."""

    if target not in TEXT_INDEX_SPECS:
        raise ValueError("Unknown text-index target: %s" % target)
    if chunk_size < 1:
        raise ValueError("CSV chunk size must be at least 1")

    root = as_dataset_paths(root)
    output_root = Path(output_root)
    years = list(years)
    signature, selected_rows = _source_signature(root, target, years, limit)
    manifest_path = _manifest_path(output_root, target)
    owned_paths = list(_owned_paths(output_root, target, years))

    if overwrite:
        _remove_paths(owned_paths)
    elif manifest_path.is_file():
        if not resume:
            raise FileExistsError(
                "Text index already exists; use --resume, --validate-only, or --overwrite: %s" % manifest_path
            )
        result = validate_text_index(root, output_root, target, years, limit)
        result["status"] = "Index completed; validated and skipped"
        return result
    elif any(path.is_file() for path in owned_paths):
        if not resume:
            raise FileExistsError("Incomplete text index found; use --resume or --overwrite")
        _remove_paths(owned_paths)

    spec = TEXT_INDEX_SPECS[target]
    vocab_path = _vocab_path(output_root, target)
    vocab_partial = _partial_path(vocab_path)
    vocab_partial.parent.mkdir(parents=True, exist_ok=True)

    text_to_id: Dict[str, int] = {}
    texts: List[str] = []
    counts = array("Q")
    missing_rows = 0
    annual_partials: Dict[int, Path] = {}
    progress = tqdm(
        total=sum(selected_rows.values()),
        desc=target + " index",
        unit="rows",
        dynamic_ncols=True,
        mininterval=1.0,
    )
    try:
        for year in years:
            source_path = root.year_dir(year) / spec["source_name"]
            final_path = _annual_id_path(output_root, year, target)
            partial_path = _partial_path(final_path)
            partial_path.parent.mkdir(parents=True, exist_ok=True)
            annual_partials[year] = partial_path
            ids = np.lib.format.open_memmap(
                str(partial_path),
                mode="w+",
                dtype=np.int32,
                shape=(selected_rows[year],),
            )
            offset = 0
            try:
                for chunk in _read_text_chunks(
                    source_path,
                    spec["text_column"],
                    selected_rows[year],
                    chunk_size,
                ):
                    values = chunk[spec["text_column"]].astype(str).to_numpy(dtype=object)
                    chunk_ids, chunk_missing = _assign_chunk(
                        values,
                        target,
                        text_to_id,
                        texts,
                        counts,
                    )
                    ids[offset : offset + len(chunk_ids)] = chunk_ids
                    offset += len(chunk_ids)
                    missing_rows += chunk_missing
                    progress.update(len(chunk_ids))
            finally:
                ids.flush()
                mmap_handle = getattr(ids, "_mmap", None)
                if mmap_handle is not None:
                    mmap_handle.close()
            if offset != selected_rows[year]:
                raise ValueError("%s year %s has an incorrect index row count" % (year, target))

        _write_vocab(vocab_partial, target, texts, counts)
    finally:
        progress.close()

    os.replace(str(vocab_partial), str(vocab_path))
    for year in years:
        os.replace(str(annual_partials[year]), str(_annual_id_path(output_root, year, target)))

    files: Dict[str, Dict[str, Any]] = {
        "vocab": _file_record(vocab_path),
    }
    for year in years:
        path = _annual_id_path(output_root, year, target)
        files[str(year)] = _file_record(
            path,
            dtype="int32",
            shape=(selected_rows[year],),
        )
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "created_at": utc_now_text(),
        "signature": signature,
        "signature_sha256": signature_digest(signature),
        "alignment": "Annual ID array row i corresponds to source CSV data record i",
        "statistics": {
            "source_rows": sum(selected_rows.values()),
            "unique_texts": len(texts),
            "missing_rows": missing_rows,
            "annual_rows": {str(year): selected_rows[year] for year in years},
        },
        "files": files,
    }
    atomic_write_json(manifest_path, manifest)
    return {
        "target": target + "_index",
        "rows": sum(selected_rows.values()),
        "unique_texts": len(texts),
        "missing_rows": missing_rows,
        "status": "Index built",
    }


def _validate_vocab(
    vocab_path: Path,
    target: str,
    unique_texts: int,
) -> np.ndarray:
    import pandas as pd

    spec = TEXT_INDEX_SPECS[target]
    counts = np.empty(unique_texts, dtype=np.uint64)
    cursor = 0
    for chunk in pd.read_csv(
        vocab_path,
        usecols=[spec["id_column"], spec["text_column"], "report_count"],
        dtype={spec["id_column"]: np.int64, spec["text_column"]: str, "report_count": np.uint64},
        chunksize=100000,
        encoding="utf-8-sig",
        keep_default_na=False,
        na_filter=False,
    ):
        ids = chunk[spec["id_column"]].to_numpy(dtype=np.int64, copy=False)
        expected = np.arange(cursor, cursor + len(chunk), dtype=np.int64)
        if not np.array_equal(ids, expected):
            raise ValueError("%s vocabulary IDs must be consecutive and match physical row numbers" % target)
        if target == "regimen" and any(is_nan_literal(value) for value in chunk[spec["text_column"]]):
            raise ValueError("Regimen vocabulary must not contain literal NaN")
        counts[cursor : cursor + len(chunk)] = chunk["report_count"].to_numpy(
            dtype=np.uint64,
            copy=False,
        )
        cursor += len(chunk)
    if cursor != unique_texts:
        raise ValueError("%s vocabulary row count differs from the manifest" % target)
    return counts


def validate_text_index(
    root: Path | DatasetPaths,
    output_root: Path,
    target: str,
    years: Sequence[int],
    limit: Optional[int],
) -> Dict[str, Any]:
    """Validate vocabulary, annual IDs, missing markers, counts, hashes, and source signatures."""

    root = as_dataset_paths(root)
    signature, selected_rows = _source_signature(root, target, years, limit)
    manifest_path = _manifest_path(Path(output_root), target)
    if not manifest_path.is_file():
        raise FileNotFoundError("Text-index manifest not found: %s" % manifest_path)
    manifest = read_json(manifest_path)
    if manifest.get("signature") != signature:
        raise ValueError("Text index differs from the current input or code signature: %s" % target)

    files = manifest.get("files", {})
    for record in files.values():
        path = Path(record["path"])
        if not path.is_file() or path.stat().st_size != int(record["size"]):
            raise ValueError("Text-index file is missing or has an invalid size: %s" % path)
        if sha256_file(path) != record["sha256"]:
            raise ValueError("Text-index file hash mismatch: %s" % path)

    unique_texts = int(manifest["statistics"]["unique_texts"])
    vocab_counts = _validate_vocab(_vocab_path(Path(output_root), target), target, unique_texts)
    actual_counts = np.zeros(unique_texts, dtype=np.uint64)
    missing_rows = 0
    spec = TEXT_INDEX_SPECS[target]
    for year in years:
        ids_path = _annual_id_path(Path(output_root), year, target)
        ids = np.load(ids_path, mmap_mode="r")
        if ids.shape != (selected_rows[year],) or ids.dtype != np.int32:
            raise ValueError("%s year %s has an invalid ID shape or dtype" % (year, target))
        if target == "demographic":
            if bool((ids < 0).any()):
                raise ValueError("Demographic IDs must not be negative")
        else:
            source_path = root.year_dir(year) / spec["source_name"]
            offset = 0
            for chunk in _read_text_chunks(
                source_path,
                spec["text_column"],
                selected_rows[year],
                100000,
            ):
                values = chunk[spec["text_column"]].astype(str).to_numpy(dtype=object)
                expected_missing = np.fromiter(
                    (is_nan_literal(value) for value in values),
                    dtype=np.bool_,
                    count=len(values),
                )
                actual_missing = np.asarray(ids[offset : offset + len(values)]) == -1
                if not np.array_equal(actual_missing, expected_missing):
                    raise ValueError("%s annual missing regimen IDs differ from the source text" % year)
                offset += len(values)
        present = np.asarray(ids[ids >= 0], dtype=np.int64)
        if present.size and int(present.max()) >= unique_texts:
            raise ValueError("%s year %s has IDs outside the vocabulary range" % (year, target))
        if present.size:
            actual_counts += np.bincount(present, minlength=unique_texts).astype(np.uint64)
        missing_rows += int((ids == -1).sum())
        mmap_handle = getattr(ids, "_mmap", None)
        if mmap_handle is not None:
            mmap_handle.close()

    if not np.array_equal(actual_counts, vocab_counts):
        raise ValueError("%s vocabulary report_count differs from annual ID counts" % target)
    if missing_rows != int(manifest["statistics"]["missing_rows"]):
        raise ValueError("%s missing-row count differs from the manifest" % target)
    return {
        "target": target + "_index",
        "rows": sum(selected_rows.values()),
        "unique_texts": unique_texts,
        "missing_rows": missing_rows,
        "status": "Index validation passed",
    }
