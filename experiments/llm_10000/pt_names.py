"""Normalize verified surface-form differences without API access or true labels."""

import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

from src.settings import digest

from .protocol import vocabulary_index

DEFAULT_RULES = Path(__file__).with_name("pt_name_rules_v2.json")


class NameNormalizer:
    def __init__(self, labels, rules):
        self.original_vocabulary = digest(labels) == rules["vocabulary_sha256"]
        self.labels, self.rules = labels, rules
        self.exact, self.basic = vocabulary_index(labels)
        self.lexical, self.aliases = {}, {}
        for pt_id, label in enumerate(labels):
            key = self.key(label)
            self.lexical[key] = None if key in self.lexical else pt_id
        for source, target in rules["word_order"]:
            if Counter(self.key(source).split()) != Counter(self.key(target).split()):
                raise ValueError("Word-order mapping changes the word content")
            self._add(source, target, "Verified equivalent word order")
        for source, target, kind in rules["lexical_forms"]:
            self._add(source, target, "Verified equivalent lexical form: " + kind)

    def key(self, text):
        # Normalize whitespace and hyphens only; retain negation, sites, acuity, numbers, and all other words.
        text = unicodedata.normalize("NFKC", text).casefold()
        text = re.sub(r"[-\u2010-\u2015]", " ", text)
        text = re.sub(r"\b[a-z]+\b", lambda m: self.rules["spelling_tokens"].get(m[0], m[0]), text)
        return " ".join(text.split())

    def _add(self, source, target, method):
        if target not in self.exact:
            if self.original_vocabulary:
                raise ValueError("Explicit mapping target is absent from the fixed PT vocabulary: " + target)
            return
        key, pt_id = self.key(source), self.exact[target]
        if key in self.aliases and self.aliases[key][0] != pt_id:
            raise ValueError("Ambiguous explicit mapping")
        # Preserve the existing concept when a surface form already maps to another PT.
        if key in self.lexical and self.lexical[key] not in (None, pt_id):
            raise ValueError("Explicit mapping conflicts with an original vocabulary name")
        self.aliases[key] = (pt_id, method)

    def resolve(self, raw):
        if not isinstance(raw, str):
            return None, "Invalid type"
        if raw in self.exact:
            return self.exact[raw], "Original name"
        key = raw.strip().casefold()
        if key in self.basic:
            return self.basic[key], "Case or surrounding whitespace" if self.basic[key] is not None else "Ambiguous"
        key = self.key(raw)
        if key in self.lexical:
            return self.lexical[key], "British/American spelling or formatting" if self.lexical[key] is not None else "Ambiguous"
        if key in self.aliases:
            return self.aliases[key]
        return None, "Unverified surface-form equivalence"

    def match(self, raw_pts):
        seen, slots = set(), []
        for position in range(20):
            raw = raw_pts[position] if position < len(raw_pts) else None
            pt_id, method = self.resolve(raw)
            if position >= len(raw_pts):
                status = "missing"
            elif not isinstance(raw, str):
                status = "invalid_type"
            elif pt_id is None:
                status = "unmatched"
            else:
                status = "duplicate" if pt_id in seen else "matched"
                seen.add(pt_id)
            slots.append(
                dict(
                    rank=position + 1,
                    raw_pt=raw,
                    status=status,
                    pt_id=pt_id,
                    pt=self.labels[pt_id] if pt_id is not None else None,
                    method=method,
                )
            )
        return slots


def load_normalizer(labels, path=DEFAULT_RULES):
    rules = json.loads(Path(path).read_text(encoding="utf-8"))
    return NameNormalizer(labels, rules)
