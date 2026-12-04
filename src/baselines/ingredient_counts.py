"""Count primary suspect ingredients and reported PTs at the case level."""

import csv
import re
import unicodedata
from dataclasses import dataclass

import numpy as np
from scipy import sparse

from src.encoding.common import sha256_file
from src.graph.constants import ROLE_TO_ID


MISSING = {
    "", "-", "nan", "na", "n/a", "none", "null", "unknown", "not reported",
    "unspecified", "not specified", "not available", "not provided",
}
ARRAYS = ("drug_ptr", "role_id", "drug_text_id", "label_ptr", "label_pt_id")


def normalize(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def ingredients(raw, aliases):
    """Prefer verified mappings, split only explicitly listed ingredients, and retain salt forms."""
    if raw in aliases:
        return aliases[raw]
    found = set()
    incomplete = False
    for token in re.split(r"[\\;]", raw):
        token = token.strip()
        if token in aliases:
            terms, missing = aliases[token]
            found.update(terms)
            incomplete |= missing
        elif token in MISSING or re.search(r"[/|+]|\s(?:and|with)\s", token):
            incomplete = True
        else:
            found.add(token)
    return tuple(sorted(found)), incomplete


def read_aliases(path):
    aliases = {}
    if path is None:
        return aliases
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not {"reported_ingredient", "canonical_ingredients"}.issubset(reader.fieldnames or ()):
            raise ValueError("Ingredient mappings lack reported_ingredient or canonical_ingredients columns")
        for row in reader:
            raw = normalize(row["reported_ingredient"])
            terms = {normalize(word) for word in row["canonical_ingredients"].split("\\")}
            terms.discard("")
            flag = row.get("incomplete", "0")
            if flag not in ("0", "1") or terms & MISSING or (terms and raw in MISSING):
                raise ValueError("Invalid missing marker or canonical ingredient in the ingredient mapping")
            value = (tuple(sorted(terms)), not terms or flag == "1")
            if raw in aliases and aliases[raw] != value:
                raise ValueError("Conflicting mappings for the same source ingredient: " + raw)
            aliases[raw] = value
    return aliases


def checked_drug_vocab(cohort):
    """Verify indexes for drug IDs, roles, and labels in the current cohort."""
    path = cohort.inputs.vocab / "drug_vocab.csv"
    vocab_hash = sha256_file(path)
    for part in cohort.parts:
        if part.manifest["signature"]["sources"]["drug_vocab"]["sha256"] != vocab_hash:
            raise ValueError("The drug vocabulary differs from the drug_text_id mapping used for graph construction")
        for name in ARRAYS:
            record = part.manifest["files"][name]
            if sha256_file(part.index_dir / (name + ".npy")) != record["sha256"]:
                raise ValueError(f"Annual case indexes differ from the graph manifest: {part.index_dir.name}/{name}")
    return path


@dataclass
class Vocabulary:
    names: tuple
    ptr: np.ndarray
    ids: np.ndarray
    incomplete: np.ndarray

    @classmethod
    def read(cls, path, aliases, frozen_names=None):
        definitions = dict(aliases)
        entries = {}
        with path.open(encoding="utf-8-sig", newline="") as handle:
            for item in csv.DictReader(handle):
                index = int(item["drug_text_id"])
                if index in entries:
                    raise ValueError("Duplicate drug_text_id in the drug vocabulary")
                _, marker, raw = item["Drugs"].rstrip().rpartition("; active ingredient was ")
                raw = normalize(raw.removesuffix(".")) if marker else ""
                if raw not in definitions:
                    definitions[raw] = ingredients(raw, aliases)
                entries[index] = definitions[raw]
        if entries and (min(entries) != 0 or max(entries) != len(entries) - 1):
            raise ValueError("Drug text IDs must be consecutive and start at zero")

        if frozen_names is None:
            names = tuple(sorted({name for terms, _ in definitions.values() for name in terms}))
        else:
            names = frozen_names
        by_name = {name: i for i, name in enumerate(names)}
        ptr, ids, incomplete = [0], [], []
        for i in range(len(entries)):
            terms, missing = entries[i]
            known = [by_name[name] for name in terms if name in by_name]
            ids.extend(known)
            ptr.append(len(ids))
            incomplete.append(missing or len(known) != len(terms))
        vocab = cls(
            names, np.asarray(ptr, dtype=np.int64), np.asarray(ids, dtype=np.int64), np.asarray(incomplete, dtype=bool)
        )
        return vocab, definitions


def expand(ptr, rows):
    """Expand selected sparse rows into batch row IDs and original array positions."""
    starts = ptr[rows]
    lengths = ptr[rows + 1] - starts
    owners = np.repeat(np.arange(len(rows)), lengths)
    positions = np.repeat(starts - (lengths.cumsum() - lengths), lengths) + np.arange(len(owners))
    return owners, positions


def binary_matrix(rows, columns, shape):
    matrix = sparse.csr_matrix((np.ones(len(rows), dtype=np.int64), (rows, columns)), shape=shape)
    matrix.data.fill(1)
    return matrix


def case_blocks(cohort, rows, vocab, size):
    """Deduplicate PS ingredients and true PTs per case using the current cohort vocabulary."""
    for i, part in enumerate(cohort.parts):
        offset = cohort.offsets[i]
        selected = rows[(rows >= offset) & (rows < cohort.offsets[i + 1])] - offset
        arrays = {name: np.load(part.index_dir / (name + ".npy"), mmap_mode="r") for name in ARRAYS}
        for start in range(0, len(selected), size):
            batch = selected[start : start + size]
            owners, positions = expand(arrays["drug_ptr"], batch)
            ps = arrays["role_id"][positions] == ROLE_TO_ID["PS"]
            owners = owners[ps]
            text_ids = arrays["drug_text_id"][positions[ps]]
            if np.any((text_ids < 0) | (text_ids >= len(vocab.incomplete))):
                raise ValueError("Primary suspect drug text IDs exceed the current cohort vocabulary")
            records, offsets = expand(vocab.ptr, text_ids)
            x = binary_matrix(owners[records], vocab.ids[offsets], (len(batch), len(vocab.names)))
            has_ps = np.bincount(owners, minlength=len(batch)) > 0
            incomplete = np.bincount(owners[vocab.incomplete[text_ids]], minlength=len(batch)) > 0
            label_rows, positions = expand(arrays["label_ptr"], batch)
            y = binary_matrix(label_rows, arrays["label_pt_id"][positions], (len(batch), len(cohort.labels)))
            yield x, y, has_ps, incomplete


@dataclass
class Frequencies:
    names: tuple
    support: np.ndarray
    pairs: sparse.csr_matrix
    global_counts: np.ndarray
    cases: int

    @classmethod
    def fit(cls, cohort, vocab):
        rows = cohort.rows["train"]
        if not len(rows):
            raise ValueError("The training set is empty")
        pairs = sparse.csr_matrix((len(vocab.names), len(cohort.labels)), dtype=np.int64)
        support = np.zeros(len(vocab.names), dtype=np.int64)
        global_counts = np.zeros(len(cohort.labels), dtype=np.int64)
        cases = 0
        for x, y, _, _ in case_blocks(cohort, rows, vocab, 65536):
            pairs += (x.T @ y).tocsr()
            support += np.asarray(x.sum(axis=0)).ravel()
            global_counts += np.asarray(y.sum(axis=0)).ravel()
            cases += x.shape[0]
        if cases != len(rows):
            raise ValueError("Some training cases have no corresponding annual index")
        keep = np.flatnonzero(support)
        return cls(tuple(vocab.names[i] for i in keep), support[keep], pairs[keep], global_counts, cases)

    def save(self, path):
        with path.open("wb") as handle:
            np.savez_compressed(
                handle, names=np.asarray(self.names, dtype=str), support=self.support,
                ptr=self.pairs.indptr, ids=self.pairs.indices, counts=self.pairs.data,
                global_counts=self.global_counts, cases=np.int64(self.cases),
            )

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            names = tuple(data["names"].tolist())
            support, global_counts, cases = data["support"], data["global_counts"], int(data["cases"])
            pairs = sparse.csr_matrix(
                (data["counts"], data["ids"], data["ptr"]), shape=(len(names), len(global_counts))
            )
        if cases <= 0 or len(names) != len(support) or np.any((support <= 0) | (support > cases)):
            raise ValueError("Invalid frozen ingredient support counts or training case count")
        pairs.check_format(full_check=True)
        return cls(names, support, pairs, global_counts, cases)
