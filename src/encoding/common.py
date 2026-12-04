from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

SCHEMA_VERSION = 2
OUTPUT_DTYPE = "float16"


@dataclass(frozen=True)
class TargetSpec:
    """Encoding conventions for five global vocabularies."""

    name: str
    text_column: str
    id_column: str
    model_kind: str
    dimension: int
    source_area: str
    source_name: str

    @property
    def output_name(self):
        return f"{self.name}_embeddings.npy"

    @property
    def truncation_mask_name(self):
        return "smiles_truncated_mask.npy" if self.name == "smiles" else None


@dataclass(frozen=True)
class WorkItem:
    """A global vocabulary and its encoded output."""

    spec: TargetSpec
    source_path: Path
    output_dir: Path

    @property
    def year(self):
        return None

    @property
    def output_path(self):
        return self.output_dir / self.spec.output_name

    @property
    def label(self):
        return self.spec.name


@dataclass
class SourceMetadata:
    """Source metadata used for strict resume checks."""

    path: str
    size: int
    rows: int
    sha256: str


def utc_now_text() -> str:
    """Return UTC time for manifest records."""

    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def sha256_file(path: Path, block_size: int = 8 * 1024 * 1024) -> str:
    """Stream file contents to compute SHA-256 without loading large files into memory."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(block_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def inspect_csv(path: Path) -> SourceMetadata:
    """Compute the hash and physical data row count in one sequential scan.

    Cleaned CSV records should occupy one physical line. Pandas parses them again
    and checks the final row count to prevent silent misalignment from embedded newlines.
    """

    if not path.is_file():
        raise FileNotFoundError("Input file not found: %s" % path)

    digest = hashlib.sha256()
    newline_count = 0
    last_byte = b""
    with path.open("rb") as handle:
        while True:
            block = handle.read(8 * 1024 * 1024)
            if not block:
                break
            digest.update(block)
            newline_count += block.count(b"\n")
            last_byte = block[-1:]
    if path.stat().st_size == 0:
        raise ValueError("Input CSV is empty: %s" % path)

    physical_lines = newline_count + (0 if last_byte == b"\n" else 1)
    rows = physical_lines - 1
    if rows < 0:
        raise ValueError("Input CSV has no header: %s" % path)
    return SourceMetadata(
        path=str(path.resolve()),
        size=path.stat().st_size,
        rows=rows,
        sha256=digest.hexdigest(),
    )


@lru_cache(maxsize=128)
def _model_asset_hash(path: Path, size: int, mtime_ns: int) -> str:
    """Use file metadata for process-local caching only; published fingerprints depend on content."""
    return sha256_file(path)


def fingerprint_model(model_dir: Path) -> str:
    """Fingerprint relative names and contents of weights, configs, tokenizers, and custom model code."""
    if not model_dir.is_dir():
        raise FileNotFoundError(f"Model directory not found: {model_dir}")
    extensions = {".json", ".py", ".txt", ".model", ".bin", ".safetensors", ".tiktoken"}
    records = []
    for path in sorted(model_dir.rglob("*")):
        rel = path.relative_to(model_dir)
        if (
            not path.is_file()
            or path.suffix.lower() not in extensions
            or any(p.startswith(".") or p == "__pycache__" for p in rel.parts)
        ):
            continue
        stat = path.stat()
        records.append([rel.as_posix(), _model_asset_hash(path, stat.st_size, stat.st_mtime_ns)])
    if not records:
        raise ValueError(f"No weights or configuration files found in model directory: {model_dir}")
    return signature_digest(records)


def atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    """Write JSON atomically using a temporary file in the same directory."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(str(temporary), str(path))


def read_json(path: Path) -> Dict[str, Any]:
    """Read UTF-8 JSON."""

    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def signature_digest(signature: Dict[str, Any]) -> str:
    """Compute a canonical run signature."""

    payload = json.dumps(signature, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def encoding_code_fingerprint() -> str:
    """Hash the Python source files used for encoding."""

    source_root = Path(__file__).resolve().parent.parent
    paths = sorted((source_root / "encoding").glob("*.py"))
    entrypoint = source_root / "run_encoding.py"
    if entrypoint.is_file():
        paths.append(entrypoint)
    digest = hashlib.sha256()
    for path in sorted(paths):
        relative = path.relative_to(source_root).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(4, "big"))
        digest.update(relative)
        with path.open("rb") as handle:
            while True:
                block = handle.read(1024 * 1024)
                if not block:
                    break
                digest.update(block)
    return digest.hexdigest()


def package_versions() -> Dict[str, str]:
    """Record library versions that affect loading, inference, or numerical output."""

    versions = {"python": platform.python_version()}
    for package in ("torch", "transformers", "numpy", "pandas"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not installed"
    return versions


def is_nan_literal(value: Any) -> bool:
    """Treat a field as missing only when its entire value is the literal NaN."""

    return isinstance(value, str) and value.strip() == "NaN"


def nearest_existing_parent(path: Path) -> Path:
    """Find the nearest existing parent for disk-space checks."""

    candidate = path.resolve()
    while not candidate.exists():
        parent = candidate.parent
        if parent == candidate:
            raise FileNotFoundError("No existing parent directory found for output path: %s" % path)
        candidate = parent
    return candidate


def output_companion_path(output_path: Path, suffix: str) -> Path:
    """Create a descriptive companion path beside the main embedding file."""

    return output_path.with_name(output_path.stem + suffix)





def finite_and_zero_counts(array: np.ndarray, block_rows: int = 8192) -> Tuple[int, int]:
    """Count non-finite elements and zero rows in chunks without copying large arrays."""

    non_finite = 0
    zero_rows = 0
    total_rows = int(array.shape[0])
    for start in range(0, total_rows, block_rows):
        block = np.asarray(array[start : start + block_rows])
        non_finite += int((~np.isfinite(block)).sum())
        zero_rows += int(np.all(block == 0, axis=1).sum())
    return non_finite, zero_rows
