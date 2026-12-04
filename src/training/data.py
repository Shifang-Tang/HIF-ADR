"""Read annual indexes, case features, and complete ground truth on demand."""

import numpy as np
import torch
from torch.utils.data import ConcatDataset
from torch_geometric.data import Batch

from src.encoding.common import read_json, sha256_file
from src.graph.constants import CASE_READOUT
from src.graph.dataset import CaseGraphDataset
from src.settings import as_dataset_paths, digest, load_labels

from .batching import graph_slices


class Cohort:
    def __init__(self, directory, ablation="none", *, with_split=True):
        self.inputs = as_dataset_paths(directory)
        self.root = self.inputs.work
        graph = self.root / "graphs" / CASE_READOUT
        self.years = sorted(
            int(p.name) for p in graph.iterdir() if p.name.isdigit() and (p / "manifest.json").is_file()
        )
        if not self.years:
            raise ValueError(f"No case graphs found: {graph}")
        self.labels = load_labels(self.inputs)
        self.parts = [CaseGraphDataset(self.root, y, ablation=ablation) for y in self.years]
        self.graphs = ConcatDataset(self.parts)
        self.offsets = np.array([0, *self.graphs.cumulative_sizes], dtype=np.int64)
        self.metadata = (self.parts[0].node_types, self.parts[0].edge_types)
        self.signatures = {str(y): p.manifest["signature_sha256"] for y, p in zip(self.years, self.parts)}
        vocab_hash = sha256_file(self.inputs.label_file)
        for part in self.parts:
            if part.manifest["signature"]["sources"]["label_pt"]["sha256"] != vocab_hash:
                raise ValueError("Label encoding or order differs from graph construction")
        self.rows = {}
        self.identity = digest(self.signatures)
        if with_split:
            directory = self.root / "splits"
            record = read_json(directory / "manifest.json")
            if (
                record["graphs"] != self.signatures
                or sha256_file(directory / "rows.npz") != record["rows_sha256"]
            ):
                raise ValueError("Case graphs differ from the split manifest; rebuild the split")
            if self.inputs.data is not None and record.get("case_splits_sha256") != sha256_file(
                self.inputs.data / "case_splits.parquet"
            ):
                raise ValueError("Case splits differ from the current case_splits.parquet; rebuild the split")
            with np.load(directory / "rows.npz", allow_pickle=False) as bundle:
                for split in ("train", "validation", "test"):
                    self.rows[split] = np.concatenate(
                        [bundle[f"{y}_{split}"] + self.offsets[i] for i, y in enumerate(self.years)]
                    )
            self.identity = digest([self.signatures, record["rows_sha256"]])

    def column(self, name):
        return np.concatenate([np.load(p.index_dir / (name + ".npy"), mmap_mode="r") for p in self.parts])

    def select_ids(self, ids, eligible=None):
        candidates = np.arange(len(self.graphs)) if eligible is None else eligible
        keys = self.column("caseid")[candidates]
        order = np.argsort(keys)
        ids = np.asarray(ids, dtype=np.int64)
        pos = np.searchsorted(keys[order], ids)
        if (
            len(np.unique(ids)) != len(ids)
            or (pos >= len(keys)).any()
            or not np.array_equal(keys[order[pos]], ids)
        ):
            raise ValueError("Selected CASEIDs are duplicated or outside the target set")
        return candidates[order[pos]]

    def frequencies(self, rows):
        counts = np.zeros(len(self.labels), dtype=np.int64)
        for i, part in enumerate(self.parts):
            selected = rows[(rows >= self.offsets[i]) & (rows < self.offsets[i + 1])] - self.offsets[i]
            ptr = np.load(part.index_dir / "label_ptr.npy", mmap_mode="r")
            labels = np.load(part.index_dir / "label_pt_id.npy", mmap_mode="r")
            for start in range(0, len(selected), 8192):
                block = selected[start : start + 8192]
                sizes = ptr[block + 1] - ptr[block]
                indexes = np.arange(sizes.sum()) + np.repeat(ptr[block] - (np.cumsum(sizes) - sizes), sizes)
                counts += np.bincount(labels[indexes], minlength=len(counts))
        return torch.from_numpy(counts)

    def component_counts(self, rows):
        nodes, edges = np.empty(len(rows), dtype=np.int64), np.empty(len(rows), dtype=np.int64)
        for i, part in enumerate(self.parts):
            selected = (rows >= self.offsets[i]) & (rows < self.offsets[i + 1])
            if selected.any():
                nodes[selected], edges[selected] = part.component_counts(rows[selected] - self.offsets[i])
        return nodes, edges

    def loader(self, rows, size, *, max_nodes=90_000, max_edges=140_000):
        for offset in range(0, len(rows), size):
            logical = rows[offset : offset + size]
            nodes, edges = self.component_counts(logical)
            for section in graph_slices(nodes, edges, max_nodes, max_edges):
                yield Batch.from_data_list([self.graphs[int(row)] for row in logical[section]])


def encoder_identity(cohort):
    directory = cohort.root / "embeddings" / "global"
    return {
        name: read_json(directory / (name + "_embeddings.manifest.json"))["signature"]["model"]["fingerprint"]
        for name in ("drug_text", "smiles")
    }


def check_encoders(reference, cohort):
    actual = encoder_identity(cohort)
    for name, fingerprint in reference.items():
        if actual[name] != "empty" and fingerprint != "empty" and actual[name] != fingerprint:
            raise ValueError(f"The frozen model uses a different {name} encoder from the current cases")


def stable_validation_indices(
    length: int,
    sample_size: int = 100_000,
    seed: int = 20_260_810,
) -> np.ndarray:
    """Select validation cases by fixed hash priorities independently of global RNG state."""

    if length <= 0 or sample_size <= 0:
        raise ValueError("Validation set length and sample size must be positive")
    count = min(length, sample_size)
    if count == length:
        return np.arange(length, dtype=np.int64)
    indices = np.arange(length, dtype=np.uint64)
    values = indices + np.uint64(seed)
    values = (values ^ (values >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    values = (values ^ (values >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    values = values ^ (values >> np.uint64(31))
    selected = np.argpartition(values, count - 1)[:count]
    return np.sort(selected.astype(np.int64, copy=False))
