from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from src.encoding.common import read_json, sha256_file, signature_digest

from .constants import (
    CASE_FEATURE_COLUMNS,
    CASE_READOUT,
    GRAPH_SCHEMA_VERSION,
    INDEX_ARRAY_SPECS,
    ROLES,
    case_edge_types,
)
from .ps_only import PSOnlySelection, select_ps_context

CASE_NODE_TYPES = ("case", "demographic", "drug", "regimen", "indication")


def _edge_index(source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    if source.numel() == 0:
        return torch.empty((2, 0), dtype=torch.long)
    return torch.stack([source.long(), target.long()], dim=0)


def _copy_tensor(array: Any, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
    copied = np.array(array, copy=True)
    tensor = torch.from_numpy(copied)
    return tensor.to(dtype=dtype) if dtype is not None else tensor


class CaseGraphDataset(Dataset):
    """Build individual heterogeneous case graphs from compact annual indexes and shared embeddings."""

    def __init__(
        self,
        root: Path,
        year: int,
        topology: str = CASE_READOUT,
        embedding_root: Optional[Path] = None,
        graph_root: Optional[Path] = None,
        ablation: str = "none",
    ):
        if topology != CASE_READOUT:
            raise ValueError("Unknown graph topology: %s" % topology)
        if ablation not in ("none", "no-regimen", "ps-only"):
            raise ValueError("Unknown ablation mode: %s" % ablation)
        if ablation != "none" and topology != CASE_READOUT:
            raise ValueError("Node ablations support only the case_readout topology")
        self.remove_regimen = ablation == "no-regimen"
        self.ps_only = ablation == "ps-only"
        self.root = Path(root).resolve()
        self.embedding_root = (
            Path(embedding_root).resolve() if embedding_root is not None else self.root / "embeddings"
        )
        self.graph_root = Path(graph_root).resolve() if graph_root is not None else self.root / "graphs"
        self.year = int(year)
        self.topology = topology
        self.index_dir = self.graph_root / self.topology / str(self.year)
        self.manifest = self._load_manifest()
        self.num_cases = int(self.manifest["statistics"]["cases"])
        self.num_label_classes = int(self.manifest["statistics"]["label_classes"])
        self._index_arrays: Optional[Dict[str, np.ndarray]] = None
        self._embedding_arrays: Optional[Dict[str, np.ndarray]] = None

    @property
    def readout_node_type(self) -> str:
        return "case"

    @property
    def node_types(self) -> Tuple[str, ...]:
        if self.remove_regimen:
            return tuple(node for node in CASE_NODE_TYPES if node != "regimen")
        return CASE_NODE_TYPES

    @property
    def edge_types(self) -> Tuple[Tuple[str, str, str], ...]:
        return case_edge_types(remove_regimen=self.remove_regimen)

    def _load_manifest(self) -> Dict[str, Any]:
        manifest_path = self.index_dir / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError("Annual graph-index manifest not found: %s" % manifest_path)
        manifest = read_json(manifest_path)
        if int(manifest.get("schema_version", -1)) != GRAPH_SCHEMA_VERSION:
            raise ValueError("Incompatible graph-index manifest version")
        if manifest.get("signature_sha256") != signature_digest(manifest.get("signature", {})):
            raise ValueError("Graph-index manifest signature digest mismatch")
        if int(manifest.get("signature", {}).get("year", -1)) != self.year:
            raise ValueError("Graph-index manifest year mismatch")
        if manifest.get("topologies") != [self.topology] or manifest.get("signature", {}).get(
            "topologies"
        ) != [self.topology]:
            raise ValueError("Graph-index manifest differs from the selected topology")
        self._validate_index_files(manifest)
        self._validate_embedding_manifest_signatures(manifest)
        return manifest

    def _validate_index_files(self, manifest: Dict[str, Any]) -> None:
        files = manifest.get("files", {})
        for name, expected_dtype in INDEX_ARRAY_SPECS.items():
            record = files.get(name)
            if not isinstance(record, dict):
                raise ValueError("Graph-index manifest lacks array: %s" % name)
            path = self.index_dir / record.get("path", "")
            if not path.is_file() or path.stat().st_size != int(record.get("size", -1)):
                raise ValueError("Graph-index array is missing or has an invalid size: %s" % path)
            array = np.load(path, mmap_mode="r")
            if list(array.shape) != record.get("shape") or array.dtype != np.dtype(expected_dtype):
                raise ValueError("Graph-index array has an invalid shape or dtype: %s" % path)
            mmap_handle = getattr(array, "_mmap", None)
            if mmap_handle is not None:
                mmap_handle.close()

    def _validate_embedding_manifest_signatures(self, manifest: Dict[str, Any]) -> None:
        expected = manifest.get("signature", {}).get("embeddings", {})
        locations = {
            "drug_text": self.embedding_root / "global" / "drug_text_embeddings.npy",
            "smiles": self.embedding_root / "global" / "smiles_embeddings.npy",
            "indication": self.embedding_root / "global" / "indication_embeddings.npy",
            "demographic": self.embedding_root / "global" / "demographic_embeddings.npy",
            "regimen": self.embedding_root / "global" / "regimen_embeddings.npy",
        }
        for target, embedding_path in locations.items():
            manifest_path = embedding_path.with_name(embedding_path.stem + ".manifest.json")
            if not embedding_path.is_file() or not manifest_path.is_file():
                raise FileNotFoundError("Final embedding or manifest not found: %s" % embedding_path)
            current = read_json(manifest_path)
            if current.get("signature_sha256") != expected.get(target, {}).get("signature_sha256"):
                raise ValueError("Embedding signature changed; rebuild graph indexes: %s" % target)
            current_signature = current.get("signature", {})
            if current.get("signature_sha256") != signature_digest(current_signature):
                raise ValueError("Embedding manifest signature digest mismatch: %s" % target)
            current_file = current.get("files", {}).get("embeddings", {})
            expected_file = expected.get(target, {})
            if current_file.get("sha256") != expected_file.get("file_sha256"):
                raise ValueError("Embedding file SHA record changed; rebuild graph indexes: %s" % target)
            if int(current_file.get("size", -1)) != embedding_path.stat().st_size:
                raise ValueError("Embedding file size differs from the manifest: %s" % target)
        for target in ("demographic", "regimen"):
            expected_id = expected.get(target + "_id", {})
            index_manifest_path = self.embedding_root / "global" / (target + "_index.manifest.json")
            id_path = self.embedding_root / str(self.year) / (target + "_id.npy")
            if not index_manifest_path.is_file() or not id_path.is_file():
                raise FileNotFoundError("Unique-text index or annual IDs not found: %s" % target)
            current_index = read_json(index_manifest_path)
            current_signature = current_index.get("signature", {})
            if current_index.get("signature_sha256") != signature_digest(current_signature):
                raise ValueError("Unique-text index manifest signature digest mismatch: %s" % target)
            if current_index.get("signature_sha256") != expected_id.get("index_signature_sha256"):
                raise ValueError("Unique-text index signature changed; rebuild graph indexes: %s" % target)
            current_file = current_index.get("files", {}).get(str(self.year), {})
            if (
                current_file.get("sha256") != expected_id.get("file_sha256")
                or int(current_file.get("size", -1)) != id_path.stat().st_size
            ):
                raise ValueError("Annual text ID record changed; rebuild graph indexes: %s" % target)
            array = np.load(id_path, mmap_mode="r")
            if list(array.shape) != expected_id.get("shape") or array.dtype != np.int32:
                raise ValueError("Annual text ID shape or dtype changed: %s" % target)
            mmap_handle = getattr(array, "_mmap", None)
            if mmap_handle is not None:
                mmap_handle.close()
            if sha256_file(id_path) != expected_id.get("file_sha256"):
                raise ValueError("Annual text ID contents changed; rebuild graph indexes: %s" % target)

    def _ensure_open(self) -> None:
        if self._index_arrays is None:
            self._index_arrays = {
                name: np.load(self.index_dir / (name + ".npy"), mmap_mode="r") for name in INDEX_ARRAY_SPECS
            }
        if self._embedding_arrays is None:
            demographic_path = self.embedding_root / "global" / "demographic_embeddings.npy"
            self._embedding_arrays = {
                "drug_text": np.load(
                    self.embedding_root / "global" / "drug_text_embeddings.npy",
                    mmap_mode="r",
                ),
                "smiles": np.load(
                    self.embedding_root / "global" / "smiles_embeddings.npy",
                    mmap_mode="r",
                ),
                "indication": np.load(
                    self.embedding_root / "global" / "indication_embeddings.npy",
                    mmap_mode="r",
                ),
                "demographic": np.load(
                    demographic_path,
                    mmap_mode="r",
                ),
            }
            if not self.remove_regimen:
                self._embedding_arrays["regimen"] = np.load(
                    self.embedding_root / "global" / "regimen_embeddings.npy",
                    mmap_mode="r",
                )
            expected = self.manifest["signature"]["embeddings"]
            for target, array in self._embedding_arrays.items():
                record = expected[target]
                if list(array.shape) != record["shape"] or array.dtype != np.float16:
                    raise ValueError("Actual embedding shape or dtype changed: %s" % target)

    def __getstate__(self) -> Dict[str, Any]:
        state = dict(self.__dict__)
        state["_index_arrays"] = None
        state["_embedding_arrays"] = None
        return state

    def __len__(self) -> int:
        return self.num_cases

    def component_counts(self, rows):
        """Count complete graph components before allocating node features."""
        self._ensure_open()
        index = self._index_arrays
        counts = [index[name][rows + 1] - index[name][rows] for name in (
            "drug_ptr", "indication_ptr", "drug_indication_ptr"
        )]
        if self.ps_only:
            counts = np.array([
                (selection.drug_indices.numel(), selection.indication_indices.numel(),
                 selection.relation_source.numel())
                for selection in (self._ps_selection(int(row)) for row in rows)
            ], dtype=np.int64).reshape(-1, 3).T
        drugs, indications, relations = counts
        return (
            2 + (1 if self.remove_regimen else 2) * drugs + indications,
            2 + (2 if self.remove_regimen else 4) * drugs + 2 * indications + 2 * relations,
        )

    def _ps_selection(self, case_row: int) -> PSOnlySelection:
        assert self._index_arrays is not None
        index = self._index_arrays
        drug_start, drug_end = map(int, index["drug_ptr"][case_row : case_row + 2])
        indi_start, indi_end = map(int, index["indication_ptr"][case_row : case_row + 2])
        edge_start, edge_end = map(int, index["drug_indication_ptr"][case_row : case_row + 2])
        return select_ps_context(
            _copy_tensor(index["role_id"][drug_start:drug_end], dtype=torch.long),
            torch.zeros(drug_end - drug_start, dtype=torch.long),
            torch.zeros(indi_end - indi_start, dtype=torch.long),
            _copy_tensor(index["drug_indication_src"][edge_start:edge_end], dtype=torch.long),
            _copy_tensor(index["drug_indication_dst"][edge_start:edge_end], dtype=torch.long),
            _copy_tensor(index["regimen_id"][drug_start:drug_end] >= 0),
            num_cases=1,
        )

    def _node_features(
        self, case_row: int, selection: Optional[PSOnlySelection] = None
    ) -> Dict[str, torch.Tensor]:
        assert self._index_arrays is not None
        assert self._embedding_arrays is not None
        index = self._index_arrays
        embeddings = self._embedding_arrays

        drug_start = int(index["drug_ptr"][case_row])
        drug_end = int(index["drug_ptr"][case_row + 1])
        drug_rows = (
            slice(drug_start, drug_end) if selection is None else selection.drug_indices.numpy() + drug_start
        )
        drug_text_ids = np.asarray(index["drug_text_id"][drug_rows])
        smiles_ids = np.asarray(index["smiles_id"][drug_rows])
        drug_text_x = _copy_tensor(embeddings["drug_text"][drug_text_ids])
        smiles_present = smiles_ids >= 0
        smiles_x = torch.zeros((len(smiles_ids), 768), dtype=torch.float16)
        if bool(smiles_present.any()):
            smiles_x[torch.from_numpy(smiles_present)] = _copy_tensor(
                embeddings["smiles"][smiles_ids[smiles_present]]
            )
        present_column = torch.from_numpy(smiles_present.copy()).to(dtype=torch.float16)[:, None]

        indication_start = int(index["indication_ptr"][case_row])
        indication_end = int(index["indication_ptr"][case_row + 1])
        indication_rows = (
            slice(indication_start, indication_end)
            if selection is None
            else selection.indication_indices.numpy() + indication_start
        )
        indication_ids = np.asarray(index["indication_id"][indication_rows])
        if len(indication_ids):
            indication_x = _copy_tensor(embeddings["indication"][indication_ids])
        else:
            indication_x = torch.empty((0, 4096), dtype=torch.float16)

        demographic_id = int(index["demographic_id"][case_row])
        features = {
            "demographic": _copy_tensor(embeddings["demographic"][demographic_id : demographic_id + 1]),
            "drug": torch.cat([drug_text_x, smiles_x, present_column], dim=1),
            "drug_smiles_present": torch.from_numpy(smiles_present.copy()),
            "indication": indication_x,
            "case": _copy_tensor(index["case_features"][case_row : case_row + 1], dtype=torch.float32),
        }
        if selection is not None:
            features["case"] = selection.case_features.clone()
        if self.remove_regimen:
            features["case"][:, CASE_FEATURE_COLUMNS.index("regimen_present_count")] = 0
        else:
            regimen_ids = np.asarray(index["regimen_id"][drug_rows])
            regimen_present = regimen_ids >= 0
            regimen_x = torch.zeros((len(regimen_ids), 4096), dtype=torch.float16)
            if bool(regimen_present.any()):
                regimen_x[torch.from_numpy(regimen_present)] = _copy_tensor(
                    embeddings["regimen"][regimen_ids[regimen_present]]
                )
            features["regimen"] = regimen_x
            features["regimen_present"] = torch.from_numpy(regimen_present.copy())
        return features

    def _common_edges(
        self, case_row: int, selection: Optional[PSOnlySelection] = None
    ) -> Dict[Tuple[str, str, str], torch.Tensor]:
        assert self._index_arrays is not None
        index = self._index_arrays
        drug_start = int(index["drug_ptr"][case_row])
        drug_end = int(index["drug_ptr"][case_row + 1])
        drug_count = drug_end - drug_start if selection is None else selection.drug_indices.numel()
        local_drugs = torch.arange(drug_count, dtype=torch.long)

        edge_start = int(index["drug_indication_ptr"][case_row])
        edge_end = int(index["drug_indication_ptr"][case_row + 1])
        drug_to_indication = _edge_index(
            _copy_tensor(index["drug_indication_src"][edge_start:edge_end], dtype=torch.long),
            _copy_tensor(index["drug_indication_dst"][edge_start:edge_end], dtype=torch.long),
        )
        if selection is not None:
            drug_to_indication = _edge_index(selection.relation_source, selection.relation_target)
        edges = {
            ("drug", "indicated_for", "indication"): drug_to_indication,
            ("indication", "treated_with", "drug"): drug_to_indication.flip(0),
        }
        if not self.remove_regimen:
            edges[("drug", "administered_as", "regimen")] = _edge_index(local_drugs, local_drugs)
            edges[("regimen", "regimen_of", "drug")] = _edge_index(local_drugs, local_drugs)
        return edges

    def _attach_readout(self, data: Any, case_row: int) -> None:
        assert self._index_arrays is not None
        index = self._index_arrays
        readout = data[self.readout_node_type]
        readout.PRIMARYID = torch.tensor([int(index["primaryid"][case_row])], dtype=torch.long)
        readout.CASEID = torch.tensor([int(index["caseid"][case_row])], dtype=torch.long)
        readout.case_row_id = torch.tensor([case_row], dtype=torch.long)
        readout.year = torch.tensor([self.year], dtype=torch.long)
        labels_start = int(index["label_ptr"][case_row])
        labels_end = int(index["label_ptr"][case_row + 1])
        labels = np.asarray(index["label_pt_id"][labels_start:labels_end])
        y = torch.zeros((1, self.num_label_classes), dtype=torch.bool)
        y[0, torch.from_numpy(labels.copy()).long()] = True
        readout.y = y

    def _build_case_graph(
        self,
        case_row: int,
        features: Dict[str, torch.Tensor],
        selection: Optional[PSOnlySelection] = None,
    ):
        from torch_geometric.data import HeteroData

        assert self._index_arrays is not None
        data = HeteroData()
        data["case"].x = features["case"]
        data["demographic"].x = features["demographic"]
        data["drug"].x = features["drug"]
        data["drug"].smiles_present = features["drug_smiles_present"]
        if not self.remove_regimen:
            data["regimen"].x = features["regimen"]
            data["regimen"].present_mask = features["regimen_present"]
        data["indication"].x = features["indication"]

        index = self._index_arrays
        start = int(index["drug_ptr"][case_row])
        end = int(index["drug_ptr"][case_row + 1])
        role_ids = _copy_tensor(index["role_id"][start:end], dtype=torch.long)
        if selection is not None:
            role_ids = role_ids[selection.drug_indices]
        edges = self._common_edges(case_row, selection)
        one = torch.zeros(1, dtype=torch.long)
        edges[("case", "has_demo", "demographic")] = _edge_index(one, one)
        edges[("demographic", "demo_of", "case")] = _edge_index(one, one)
        for role_id, role in enumerate(ROLES):
            members = torch.nonzero(role_ids == role_id, as_tuple=False).flatten()
            cases = torch.zeros(len(members), dtype=torch.long)
            if self.remove_regimen:
                edges[("case", "has_drug_%s" % role, "drug")] = _edge_index(cases, members)
                edges[("drug", "drug_%s_of" % role, "case")] = _edge_index(members, cases)
            else:
                edges[("case", "has_regimen_%s" % role, "regimen")] = _edge_index(cases, members)
                edges[("regimen", "regimen_%s_of" % role, "case")] = _edge_index(members, cases)

        indication_start = int(index["indication_ptr"][case_row])
        indication_end = int(index["indication_ptr"][case_row + 1])
        indication_count = (
            indication_end - indication_start if selection is None else selection.indication_indices.numel()
        )
        indications = torch.arange(indication_count, dtype=torch.long)
        cases = torch.zeros(len(indications), dtype=torch.long)
        edges[("case", "has_indi", "indication")] = _edge_index(cases, indications)
        edges[("indication", "indi_of", "case")] = _edge_index(indications, cases)
        for edge_type in self.edge_types:
            data[edge_type].edge_index = edges.get(edge_type, torch.empty((2, 0), dtype=torch.long))
        self._attach_readout(data, case_row)
        return data

    def __getitem__(self, case_row: int):
        if case_row < 0:
            case_row += self.num_cases
        if case_row < 0 or case_row >= self.num_cases:
            raise IndexError("Case index out of bounds: %s" % case_row)
        self._ensure_open()
        selection = self._ps_selection(case_row) if self.ps_only else None
        features = self._node_features(case_row, selection)
        return self._build_case_graph(case_row, features, selection)
