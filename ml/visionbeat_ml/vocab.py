"""Sign vocabulary.

The vocabulary CSV (configs/vocab_v1.csv) lists every sign the model knows, with the words it
produces in each output language. Class 0 is always the background ("no sign") class.
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

BACKGROUND_LABEL = "_background"
LANGUAGES = ("en", "te", "hi")


@dataclass
class Sign:
    gloss: str          # stable id used in clip labels, e.g. "WATER"
    category: str
    text: dict          # language code -> word or phrase


class Vocabulary:
    def __init__(self, signs: list[Sign]):
        glosses = [s.gloss for s in signs]
        if len(set(glosses)) != len(glosses):
            raise ValueError("duplicate gloss in vocabulary")
        if BACKGROUND_LABEL in glosses:
            raise ValueError(f"{BACKGROUND_LABEL} is reserved")
        self.signs = signs
        self.labels = [BACKGROUND_LABEL] + glosses
        self.index = {g: i for i, g in enumerate(self.labels)}

    def __len__(self) -> int:
        return len(self.labels)

    @classmethod
    def from_csv(cls, path: Path) -> "Vocabulary":
        with open(path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        return cls([Sign(r["gloss"].strip(), r.get("category", "").strip(),
                         {lang: r.get(lang, "").strip() for lang in LANGUAGES}) for r in rows])

    def to_json(self) -> str:
        """labels.json shipped next to the model on the device."""
        entries = [{"id": 0, "gloss": BACKGROUND_LABEL, "category": "", "text": {}}]
        entries += [{"id": i + 1, "gloss": s.gloss, "category": s.category, "text": s.text}
                    for i, s in enumerate(self.signs)]
        return json.dumps({"labels": entries}, ensure_ascii=False, indent=1)
