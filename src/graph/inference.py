"""Process unlabeled cases with the node features and edge rules used during training."""

import unicodedata
from functools import lru_cache

import numpy as np
from rdkit import Chem

from src.encoding.common import fingerprint_model
from src.encoding.encoders import LlamaTextEncoder, MolFormerEncoder

from .constants import CASE_READOUT, ROLE_TO_ID
from .dataset import CaseGraphDataset


MISSING_DEMOGRAPHIC = "Age was NaN; age group was NaN; sex was NaN; body weight was NaN."


@lru_cache(maxsize=65536)
def canonicalize_smiles(value):
    mol = Chem.MolFromSmiles(value)
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True) if mol is not None else None


def unique_indications(values):
    """Preserve the first occurrence and order of indication names."""
    seen = set()
    for value in values:
        text = " ".join(value.split())
        if not text or text.casefold() in {"nan", "none", "<na>"}:
            continue
        key = unicodedata.normalize("NFKC", text).casefold()
        if key not in seen:
            seen.add(key)
            yield text


def optional_text(value):
    if value is None or isinstance(value, str) and value.strip() in {"", "NaN"}:
        return None
    if not isinstance(value, str):
        raise ValueError("Case text fields must be strings or null")
    return value.strip()


class CaseEncoders:
    def __init__(self, config, fingerprints, device):
        self.config, self.fingerprints, self.device = config, fingerprints, device
        self.models = {}

    def vectors(self, texts, molecular=False):
        unique = list(dict.fromkeys(x for x in texts if x is not None))
        ids = {value: i for i, value in enumerate(unique)}
        name, field = ("molformer", "smiles") if molecular else ("llama", "drug_text")
        if unique:
            if name not in self.models:
                path = self.config[name]
                expected = self.fingerprints[field]
                if expected != "empty" and fingerprint_model(path) != expected:
                    raise ValueError(f"{name} weights or tokenizer differ from those used for training")
                cls = MolFormerEncoder if molecular else LlamaTextEncoder
                self.models[name] = cls(path, device=self.device)
            vectors = self.models[name].encode(unique).embeddings.astype(np.float16)
        else:
            vectors = np.empty((0, 768 if molecular else 4096), dtype=np.float16)
        return np.array([ids.get(x, -1) for x in texts], dtype=np.int64), vectors


class InputCase(CaseGraphDataset):
    """Pass single-case in-memory indexes to the CaseGraphDataset builder shared by training and inference."""

    def __init__(self, row, encoders, ablation):
        case = row.get("case")
        if (
            not isinstance(case, dict)
            or not isinstance(case.get("medications"), list)
            or not case["medications"]
        ):
            raise ValueError("Each case requires case.medications and at least one medication record")
        meds = sorted(case["medications"], key=lambda med: int(med["drug_seq"]))
        seq = [int(m["drug_seq"]) for m in meds]
        if len(set(seq)) != len(seq):
            raise ValueError("drug_seq must be unique within each case")
        self.remove_regimen, self.ps_only = ablation == "no-regimen", ablation == "ps-only"
        self.year, self.topology, self.num_cases, self.num_label_classes = 0, CASE_READOUT, 1, 0
        drug, structures, regimen, roles, terms, src, dst = [], [], [], [], {}, [], []
        for i, med in enumerate(meds):
            name = optional_text(med["drug"])
            role = str(med["role"]).upper()
            if name is None or role not in ROLE_TO_ID:
                raise ValueError("Drug text must not be empty and the role must be PS, SS, I, or C")
            drug.append(name)
            roles.append(ROLE_TO_ID[role])
            smiles = optional_text(med.get("smiles"))
            structure = canonicalize_smiles(smiles) if smiles else None
            if smiles and structure is None:
                raise ValueError(f"Drug sequence {seq[i]} has an unparseable SMILES value")
            structures.append(structure)
            regimen.append(optional_text(med.get("regimen")))
            indications = med.get("indications")
            if indications is None:
                indications = []
            if not isinstance(indications, list) or any(optional_text(x) is None for x in indications):
                raise ValueError("indications must be an array of terms or null")
            for term in unique_indications(indications):
                src.append(i)
                dst.append(terms.setdefault(term, len(terms)))
        demo = optional_text(case.get("demographic")) or MISSING_DEMOGRAPHIC
        self._index_arrays, self._embedding_arrays = {}, {}
        for key, values in (
            ("drug_text", drug),
            ("smiles", structures),
            ("regimen", regimen),
            ("indication", list(terms)),
            ("demographic", [demo]),
        ):
            ids, matrix = encoders.vectors(values, molecular=key == "smiles")
            self._index_arrays[key + "_id"] = ids
            self._embedding_arrays[key] = matrix
        counts = [roles.count(n) for n in range(4)] + [sum(r is not None for r in regimen), len(terms)]
        self._index_arrays.update(
            {
                k: np.asarray(v, dtype=np.int64)
                for k, v in {
                    "drug_ptr": [0, len(meds)],
                    "drug_seq": seq,
                    "role_id": roles,
                    "indication_ptr": [0, len(terms)],
                    "drug_indication_ptr": [0, len(src)],
                    "drug_indication_src": src,
                    "drug_indication_dst": dst,
                    "label_ptr": [0, 0],
                    "label_pt_id": [],
                    "primaryid": [row.get("PRIMARYID", 0)],
                    "caseid": [row.get("CASEID", 0)],
                }.items()
            }
        )
        self._index_arrays["case_features"] = np.array([counts], dtype=np.float32)
