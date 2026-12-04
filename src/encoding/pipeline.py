from __future__ import annotations

import csv
import math
import os
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np
from tqdm.auto import tqdm

from src.settings import DatasetPaths, as_dataset_paths

from .common import (
    OUTPUT_DTYPE,
    SCHEMA_VERSION,
    SourceMetadata,
    TargetSpec,
    WorkItem,
    atomic_write_json,
    encoding_code_fingerprint,
    fingerprint_model,
    finite_and_zero_counts,
    inspect_csv,
    is_nan_literal,
    nearest_existing_parent,
    output_companion_path,
    package_versions,
    read_json,
    sha256_file,
    signature_digest,
    utc_now_text,
)

TARGETS = {
    name: TargetSpec(name, column, name + "_id", kind, dimension, area, filename)
    for name, column, kind, dimension, area, filename in (
        ("smiles", "SMILES", "molformer", 768, "encoded", "smiles_vocab.csv"),
        ("drug_text", "Drugs", "llama", 4096, "encoded", "drug_vocab.csv"),
        ("indication", "Indications", "llama", 4096, "encoded", "indication_vocab.csv"),
        ("demographic", "Demographic", "llama", 4096, "compact", "demographic_vocab.csv"),
        ("regimen", "Regimens", "llama", 4096, "compact", "regimen_vocab.csv"),
    )
}


@dataclass
class RunOptions:
    """Reliability options for a single encoding run."""

    resume: bool = False
    overwrite: bool = False
    limit: Optional[int] = None
    csv_chunk_size: int = 10000
    batch_size: int = 16
    validate_only: bool = False
    checkpoint_interval_rows: int = 8192


def discover_years(root: Path | DatasetPaths) -> List[int]:
    return as_dataset_paths(root).years()


def resolve_work_items(root, target_names, years, output_root):
    """Read five encoding inputs from published or generated unique-text vocabularies."""
    inputs = as_dataset_paths(root)
    output = output_root / "global"
    return [
        WorkItem(spec, (output if spec.source_area == "compact" else inputs.vocab) / spec.source_name, output)
        for spec in (TARGETS[name] for name in target_names)
    ]


def _partial_path(final_path: Path) -> Path:
    return final_path.with_name(final_path.stem + ".partial" + final_path.suffix)


def _replace_published_file(partial_path: Path, final_path: Path) -> None:
    """Publish a completed file through a separate hook for interruption-recovery checks."""

    os.replace(str(partial_path), str(final_path))


class OutputBundle:
    """Manage embeddings, masks, checkpoints, and atomic publication together."""

    def __init__(
        self,
        work: WorkItem,
        total_rows: int,
        signature: Dict[str, Any],
        options: RunOptions,
    ) -> None:
        self.work = work
        self.total_rows = total_rows
        self.signature = signature
        self.signature_sha256 = signature_digest(signature)
        self.checkpoint_path = output_companion_path(work.output_path, ".checkpoint.json")
        self.pending_manifest_path = output_companion_path(work.output_path, ".pending_manifest.json")
        self.manifest_path = output_companion_path(work.output_path, ".manifest.json")
        self.fields: Dict[str, Tuple[Path, str, Tuple[int, ...]]] = {
            "embeddings": (work.output_path, OUTPUT_DTYPE, (total_rows, work.spec.dimension))
        }
        if work.spec.truncation_mask_name:
            self.fields["truncated_mask"] = (
                work.output_dir / work.spec.truncation_mask_name,
                "bool",
                (total_rows,),
            )
            self.fields["token_counts"] = (
                work.output_dir / "smiles_token_counts.npy",
                "int32",
                (total_rows,),
            )
        self.arrays: Dict[str, np.memmap] = {}
        self.phase = "encoding"
        self.effective_batch_size = options.batch_size

        if options.overwrite:
            self._remove_existing()
        self.completed_rows = self._open(options.resume)

    def _known_paths(self) -> Iterable[Path]:
        yield self.checkpoint_path
        yield self.pending_manifest_path
        yield self.manifest_path
        for final_path, _, _ in self.fields.values():
            yield final_path
            yield _partial_path(final_path)
        if self.work.spec.name == "smiles":
            audit_path = self.work.output_dir / "smiles_truncation_audit.csv"
            yield audit_path
            yield _partial_path(audit_path)

    def _remove_existing(self) -> None:
        for path in self._known_paths():
            if path.exists():
                path.unlink()

    def _open(self, resume: bool) -> int:
        existing_final = [path for path, _, _ in self.fields.values() if path.exists()]
        existing_partial = [
            _partial_path(path) for path, _, _ in self.fields.values() if _partial_path(path).exists()
        ]
        if self.manifest_path.exists():
            raise FileExistsError(
                "Final output already exists; use --validate-only or --overwrite: %s" % self.manifest_path
            )
        if existing_final and not resume:
            raise FileExistsError(
                "Final output already exists; use --validate-only or --overwrite: %s" % existing_final[0]
            )

        completed = 0
        checkpoint_exists = self.checkpoint_path.exists()
        if resume:
            if checkpoint_exists:
                checkpoint = read_json(self.checkpoint_path)
                if (
                    checkpoint.get("signature_sha256") != self.signature_sha256
                    or checkpoint.get("signature") != self.signature
                ):
                    raise ValueError("Checkpoint signature differs from the current inputs, model, or parameters; refusing to resume")
                completed = int(checkpoint.get("completed_rows", -1))
                if completed < 0 or completed > self.total_rows:
                    raise ValueError("Invalid checkpoint completed_rows")
                effective_batch_size = int(checkpoint.get("effective_batch_size", -1))
                if effective_batch_size < 1:
                    raise ValueError("Invalid checkpoint effective_batch_size")
                self.effective_batch_size = effective_batch_size
                self.phase = str(checkpoint.get("phase", "encoding"))
                if self.phase == "encoding":
                    if existing_final:
                        raise ValueError("Final output files must not exist during encoding")
                    if len(existing_partial) != len(self.fields):
                        raise ValueError("Incomplete checkpoint files; resuming is unsafe")
                elif self.phase == "publishing":
                    if completed != self.total_rows:
                        raise ValueError("Publishing-phase completed_rows must equal the total row count")
                    for final_path, _, _ in self.fields.values():
                        partial_path = _partial_path(final_path)
                        if final_path.exists() == partial_path.exists():
                            raise ValueError("Each publishing field must have exactly one final or partial file")
                    return completed
                else:
                    raise ValueError("Invalid checkpoint phase: %s" % self.phase)
            elif existing_partial:
                raise ValueError("Partial files exist without a checkpoint; resuming is unsafe")
            elif existing_final:
                raise ValueError("Final output exists without a publishing-phase checkpoint; resuming is unsafe")
        elif checkpoint_exists or existing_partial:
            raise FileExistsError("Incomplete output found; use --resume or --overwrite")

        self.work.output_dir.mkdir(parents=True, exist_ok=True)
        for name, (final_path, dtype, shape) in self.fields.items():
            partial_path = _partial_path(final_path)
            mode = "r+" if checkpoint_exists else "w+"
            self.arrays[name] = np.lib.format.open_memmap(
                str(partial_path), mode=mode, dtype=dtype, shape=shape
            )
        if completed == 0:
            self.save_checkpoint(0)
        return completed

    def save_checkpoint(
        self,
        completed_rows: int,
        phase: str = "encoding",
        effective_batch_size: Optional[int] = None,
    ) -> None:
        if effective_batch_size is not None:
            if effective_batch_size < 1:
                raise ValueError("effective_batch_size must be at least 1")
            self.effective_batch_size = int(effective_batch_size)
        for array in self.arrays.values():
            array.flush()
        atomic_write_json(
            self.checkpoint_path,
            {
                "schema_version": SCHEMA_VERSION,
                "signature": self.signature,
                "signature_sha256": self.signature_sha256,
                "completed_rows": completed_rows,
                "total_rows": self.total_rows,
                "effective_batch_size": self.effective_batch_size,
                "phase": phase,
                "updated_at": utc_now_text(),
            },
        )
        self.completed_rows = completed_rows
        self.phase = phase

    def _close_arrays(self) -> None:
        for array in self.arrays.values():
            array.flush()
            mmap_handle = getattr(array, "_mmap", None)
            if mmap_handle is not None:
                mmap_handle.close()
        self.arrays.clear()

    def finalize(self) -> None:
        """Enter publication and idempotently promote each partial file to its final path."""

        if self.phase != "publishing":
            self.save_checkpoint(self.total_rows, phase="publishing")
        self._close_arrays()
        for final_path, _, _ in self.fields.values():
            partial_path = _partial_path(final_path)
            if final_path.exists():
                continue
            if not partial_path.exists():
                raise FileNotFoundError("Partial file missing during publication: %s" % partial_path)
            _replace_published_file(partial_path, final_path)


def _read_chunks(path, columns, start_row, chunk_size):
    """Read after the completed rows while preserving literal NaN values."""
    import pandas as pd

    header = _csv_header(path)
    missing = set(columns) - set(header)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    offset = {"skiprows": start_row + 1, "header": None, "names": header} if start_row else {}
    with pd.read_csv(
        path, usecols=columns, dtype=str, chunksize=chunk_size,
        encoding="utf-8-sig", keep_default_na=False, na_filter=False, **offset,
    ) as reader:
        yield from reader





def prepare_signature(work, options, model_dir, model_compute_dtype, runtime_info):
    """Record inputs, weights, tokenization, and numerical settings for resume and graph checks."""
    required = {work.spec.text_column, work.spec.id_column}
    missing = required - set(_csv_header(work.source_path))
    if missing:
        raise ValueError(f"{work.source_path} is missing columns: {sorted(missing)}")
    source = inspect_csv(work.source_path)
    rows = source.rows if options.limit is None else min(source.rows, options.limit)
    if rows and model_dir is None:
        raise ValueError(f"Set the local model path for {work.spec.model_kind} in the configuration")
    signature = {
        "schema_version": SCHEMA_VERSION,
        "target": work.spec.name,
        "year": None,
        "target_spec": {
            "text_column": work.spec.text_column,
            "id_column": work.spec.id_column,
            "alignment_keys": [],
        },
        "source": asdict(source),
        "alignment_source": None,
        "rows": rows,
        "model": {
            "path": str(model_dir.resolve()) if rows else None,
            "fingerprint": fingerprint_model(model_dir) if rows else "empty",
            "kind": work.spec.model_kind,
            "compute_dtype": model_compute_dtype,
        },
        "code_sha256": encoding_code_fingerprint(),
        "versions": package_versions(),
        "runtime": runtime_info,
        "encoding": {
            "dimension": work.spec.dimension,
            "output_dtype": OUTPUT_DTYPE,
            "llama_pooling": "Mean of non-special tokens in the last hidden layer",
            "llama_max_tokens": 512,
            "molformer_pooling": "First token",
            "molformer_max_tokens": 202,
            "molformer_deterministic_eval": True,
            "molformer_seed": 0,
            "batch_size": options.batch_size,
            "csv_chunk_size": options.csv_chunk_size,
            "limit": options.limit,
        },
    }
    return signature, rows


def _csv_header(path: Path) -> List[str]:
    """Read CSV headers only so invalid inputs fail before loading large models."""

    if not path.is_file():
        raise FileNotFoundError("Input file not found: %s" % path)
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        try:
            return next(csv.reader(handle))
        except StopIteration:
            raise ValueError("Input CSV is empty: %s" % path)








def encode_work_item(work, encoder, options, signature, total_rows):
    """Encode chunks with checkpoints, then publish completed files and validation manifests."""
    bundle = OutputBundle(work, total_rows, signature, options)
    if bundle.phase != "publishing":
        if total_rows and getattr(encoder, "dimension", None) != work.spec.dimension:
            raise ValueError(f"Encoder dimension differs from the target definition: {work.label}")
        if hasattr(encoder, "inference_batch_size"):
            encoder.inference_batch_size = bundle.effective_batch_size
        completed = bundle.completed_rows
        columns = [work.spec.text_column, work.spec.id_column]
        with tqdm(total=total_rows, initial=completed, desc=work.label, unit="rows", mininterval=1) as progress:
            for chunk in _read_chunks(work.source_path, columns, completed, options.csv_chunk_size):
                if completed >= total_rows:
                    break
                chunk = chunk.iloc[:total_rows - completed]
                ids = chunk[work.spec.id_column].to_numpy(dtype=np.int64)
                if not np.array_equal(ids, np.arange(completed, completed + len(chunk))):
                    raise ValueError(f"{work.label} IDs are not consecutive from zero in physical row order")
                for offset in range(0, len(chunk), options.batch_size):
                    texts = chunk.iloc[offset:offset + options.batch_size][work.spec.text_column].tolist()
                    missing = np.array([is_nan_literal(text) for text in texts], dtype=bool)
                    if work.spec.name != "regimen" and missing.any():
                        raise ValueError(f"{work.label} contains a disallowed literal NaN text value")
                    output = np.zeros((len(texts), work.spec.dimension), dtype=np.float32)
                    positions = np.flatnonzero(~missing)
                    result = encoder.encode([texts[i] for i in positions]) if len(positions) else None
                    if result is not None:
                        if result.embeddings.shape != (len(positions), work.spec.dimension):
                            raise ValueError(f"Encoder returned an invalid embedding shape: {work.label}")
                        if not np.isfinite(result.embeddings).all():
                            raise ValueError(f"Encoder returned NaN or Inf: {work.label}")
                        output[positions] = result.embeddings
                    end = completed + len(texts)
                    bundle.arrays["embeddings"][completed:end] = output.astype(np.float16)
                    if "truncated_mask" in bundle.arrays:
                        if result is None or result.truncated is None or result.token_counts is None:
                            raise ValueError("MoLFormer encoder did not return truncation audit information")
                        bundle.arrays["truncated_mask"][completed:end] = result.truncated
                        bundle.arrays["token_counts"][completed:end] = result.token_counts
                    completed = end
                    progress.update(len(texts))
                    effective = int(getattr(encoder, "inference_batch_size", bundle.effective_batch_size))
                    if (effective != bundle.effective_batch_size
                            or completed - bundle.completed_rows >= options.checkpoint_interval_rows
                            or completed == total_rows):
                        bundle.save_checkpoint(completed, effective_batch_size=effective)
                        progress.set_postfix_str(f"batch size {effective}", refresh=False)
            if completed != total_rows:
                raise ValueError(f"{work.label} read {completed} rows; expected {total_rows} rows")
    bundle.finalize()
    if work.spec.name == "smiles":
        _write_smiles_audit(work, total_rows)
    manifest = _write_manifest(work, signature, bundle.fields, bundle.effective_batch_size)
    bundle.checkpoint_path.unlink(missing_ok=True)
    bundle.pending_manifest_path.unlink(missing_ok=True)
    return manifest


def _write_smiles_audit(work: WorkItem, total_rows: int) -> None:
    """Write overlength SMILES records to a UTF-8 CSV with a BOM."""

    import pandas as pd

    mask = np.load(work.output_dir / "smiles_truncated_mask.npy", mmap_mode="r")
    counts = np.load(work.output_dir / "smiles_token_counts.npy", mmap_mode="r")
    audit_path = work.output_dir / "smiles_truncation_audit.csv"
    partial_audit_path = _partial_path(audit_path)
    with partial_audit_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["smiles_id", "original_token_count", "max_token_count", "SMILES"])
        offset = 0
        for chunk in pd.read_csv(
            work.source_path,
            usecols=["smiles_id", "SMILES"],
            dtype=str,
            chunksize=10000,
            encoding="utf-8-sig",
            keep_default_na=False,
            na_filter=False,
        ):
            if offset >= total_rows:
                break
            chunk = chunk.iloc[: total_rows - offset]
            for local_row, row in enumerate(chunk.itertuples(index=False)):
                absolute = offset + local_row
                if bool(mask[absolute]):
                    writer.writerow([row.smiles_id, int(counts[absolute]), 202, row.SMILES])
            offset += len(chunk)
    _replace_published_file(partial_audit_path, audit_path)


def _write_manifest(
    work: WorkItem,
    signature: Dict[str, Any],
    fields: Dict[str, Tuple[Path, str, Tuple[int, ...]]],
    effective_batch_size: int,
) -> Dict[str, Any]:
    """Hash files resumably and atomically publish the final manifest as the last step."""

    pending_path = output_companion_path(work.output_path, ".pending_manifest.json")
    if pending_path.is_file():
        pending = read_json(pending_path)
        if pending.get("signature") != signature:
            raise ValueError("The pending manifest signature differs from the current task")
    else:
        pending = {
            "schema_version": SCHEMA_VERSION,
            "created_at": utc_now_text(),
            "signature": signature,
            "signature_sha256": signature_digest(signature),
            "files": {},
        }
        atomic_write_json(pending_path, pending)

    files: Dict[str, Any] = dict(pending.get("files", {}))
    statistics: Dict[str, Any] = {"rows": int(signature["rows"])}
    for name, (path, dtype, shape) in fields.items():
        stat = path.stat()
        cached = files.get(name, {})
        if cached.get("size") != stat.st_size or cached.get("mtime_ns") != stat.st_mtime_ns:
            files[name] = {
                "path": str(path.resolve()),
                "sha256": sha256_file(path),
                "dtype": dtype,
                "shape": list(shape),
                "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
            }
            pending["files"] = files
            atomic_write_json(pending_path, pending)
        if name == "truncated_mask":
            mask = np.load(path, mmap_mode="r")
            statistics["truncated_rows"] = int(mask.sum())
    if work.spec.name == "smiles":
        audit_path = work.output_dir / "smiles_truncation_audit.csv"
        stat = audit_path.stat()
        cached = files.get("truncation_audit", {})
        if cached.get("size") != stat.st_size or cached.get("mtime_ns") != stat.st_mtime_ns:
            files["truncation_audit"] = {
                "path": str(audit_path.resolve()),
                "sha256": sha256_file(audit_path),
                "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
            }
            pending["files"] = files
            atomic_write_json(pending_path, pending)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "created_at": pending["created_at"],
        "signature": signature,
        "signature_sha256": signature_digest(signature),
        "alignment": ("Row i corresponds to the same ID value" if work.spec.id_column else "Row i corresponds to data record i in the source CSV"),
        "encoding_runtime": {
            "effective_batch_size": int(effective_batch_size),
        },
        "statistics": statistics,
        "files": files,
    }
    manifest_path = output_companion_path(work.output_path, ".manifest.json")
    atomic_write_json(manifest_path, manifest)
    return manifest


def validate_work_item(work: WorkItem, signature: Dict[str, Any]) -> Dict[str, Any]:
    """Validate embeddings, masks, hashes, and input signatures without loading a model."""

    manifest_path = output_companion_path(work.output_path, ".manifest.json")
    if not manifest_path.is_file():
        raise FileNotFoundError("Manifest not found: %s" % manifest_path)
    manifest = read_json(manifest_path)
    if manifest.get("signature") != signature:
        raise ValueError("Final output differs from the current input, model, or encoding parameter signature: %s" % work.label)
    files = manifest.get("files", {})
    embeddings = np.load(work.output_path, mmap_mode="r")
    expected_shape = (int(signature["rows"]), work.spec.dimension)
    if embeddings.shape != expected_shape or embeddings.dtype != np.float16:
        raise ValueError("Invalid embedding shape or dtype: %s" % work.label)
    non_finite, zero_rows = finite_and_zero_counts(embeddings)
    if non_finite:
        raise ValueError("Embeddings contain %s non-finite values: %s" % (non_finite, work.label))

    if zero_rows:
        raise ValueError("Non-missing target contains %s all-zero embeddings: %s" % (zero_rows, work.label))

    if work.spec.truncation_mask_name:
        mask = np.load(work.output_dir / work.spec.truncation_mask_name, mmap_mode="r")
        counts = np.load(work.output_dir / "smiles_token_counts.npy", mmap_mode="r")
        if mask.shape != (expected_shape[0],) or counts.shape != (expected_shape[0],):
            raise ValueError("Invalid SMILES truncation mask or token-count shape")
        if not np.array_equal(np.asarray(mask), np.asarray(counts) > 202):
            raise ValueError("SMILES truncation mask differs from token counts")
        audit_path = work.output_dir / "smiles_truncation_audit.csv"
        with audit_path.open("r", encoding="utf-8-sig", newline="") as handle:
            audit_rows = sum(1 for _ in csv.reader(handle)) - 1
        if audit_rows != int(mask.sum()):
            raise ValueError("SMILES truncation audit row count differs from the mask")

    for info in files.values():
        path = Path(info["path"])
        if not path.is_file() or sha256_file(path) != info["sha256"]:
            raise ValueError("Output file hash mismatch: %s" % path)
    return {"target": work.label, "rows": expected_shape[0], "status": "Validation passed"}


def _expected_output_bytes(work: WorkItem, rows: int, source_size: int) -> int:
    """Estimate the final size of all arrays and small publication files for one target."""

    total = rows * work.spec.dimension * np.dtype(OUTPUT_DTYPE).itemsize + 4096
    if work.spec.truncation_mask_name:
        total += rows * np.dtype(np.bool_).itemsize + 4096
        total += rows * np.dtype(np.int32).itemsize + 4096
        total += source_size + 1024 * 1024
    return total + 1024 * 1024


def _allocated_bytes(path: Path) -> int:
    """Prefer allocated blocks so sparse partial files are not counted as fully allocated."""

    stat = path.stat()
    blocks = getattr(stat, "st_blocks", None)
    if blocks is not None:
        return int(blocks) * 512
    return int(stat.st_size)


def _target_owned_paths(work):
    paths = [work.output_path]
    if work.spec.name == "smiles":
        paths += [work.output_dir / name for name in (
            "smiles_truncated_mask.npy", "smiles_token_counts.npy", "smiles_truncation_audit.csv",
        )]
    return paths + [_partial_path(p) for p in paths] + [
        output_companion_path(work.output_path, suffix)
        for suffix in (".checkpoint.json", ".pending_manifest.json", ".manifest.json")
    ]


def estimate_additional_disk_bytes(
    work_items: Sequence[WorkItem],
    options: RunOptions,
) -> Dict[str, Any]:
    """Estimate additional disk space from final outputs, partial files, and pending data."""

    required = 0
    reusable = 0
    completed = 0
    details: List[Dict[str, Any]] = []
    for work in work_items:
        metadata = inspect_csv(work.source_path)
        rows = metadata.rows
        expected = _expected_output_bytes(work, rows, metadata.size)
        manifest_path = output_companion_path(work.output_path, ".manifest.json")
        if manifest_path.is_file() and work.output_path.is_file() and not options.overwrite:
            completed += 1
            details.append({"target": work.label, "required_bytes": 0, "state": "completed"})
            continue
        existing = sum(
            _allocated_bytes(path) for path in set(_target_owned_paths(work)) if path.is_file()
        )
        reusable += min(existing, expected)
        item_required = max(0, expected - existing)
        required += item_required
        details.append(
            {
                "target": work.label,
                "required_bytes": item_required,
                "state": "partial" if existing else "new",
            }
        )

    required_with_margin = int(math.ceil(required * 1.10))
    return {
        "required_bytes": required_with_margin,
        "raw_required_bytes": required,
        "reusable_bytes": reusable,
        "completed_items": completed,
        "details": details,
    }


def check_selected_disk_space(
    output_root: Path,
    work_items: Sequence[WorkItem],
    options: RunOptions,
) -> Dict[str, Any]:
    """Check the actual additional disk space needed by all production encoding targets."""

    estimate = estimate_additional_disk_bytes(work_items, options)
    parent = nearest_existing_parent(output_root)
    free_bytes = shutil.disk_usage(str(parent)).free
    required = int(estimate["required_bytes"])
    if free_bytes < required:
        raise OSError(
            "Selected encoding tasks require approximately %.1f GB of additional space; only %.1f GB is available (%s)"
            % (required / 1024**3, free_bytes / 1024**3, parent)
        )
    estimate["free_bytes"] = free_bytes
    estimate["checked_path"] = str(parent)
    return estimate
