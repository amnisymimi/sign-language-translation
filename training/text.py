"""Gloss vocabulary and CTC greedy decoding (pure Python, no torch needed).

Glosses (NIKL `sign_lang_sntenc`) are split on whitespace. The Week 3 decoder
will need its own Korean-text tokenizer; this vocab is only for the CTC baseline.
"""
from __future__ import annotations

import json
from collections import Counter
from typing import Iterable, Sequence

BLANK, PAD, UNK = "<blank>", "<pad>", "<unk>"


class Vocab:
    """Token <-> id map. Index 0 is the CTC blank (also used as padding in targets)."""

    def __init__(self, tokens: Sequence[str]):
        specials = [BLANK, UNK]
        self.itos = specials + [t for t in tokens if t not in specials]
        self.stoi = {t: i for i, t in enumerate(self.itos)}

    @property
    def blank(self) -> int:
        return 0

    @property
    def unk(self) -> int:
        return 1

    def __len__(self) -> int:
        return len(self.itos)

    @classmethod
    def build(cls, sentences: Iterable[str], min_freq: int = 1) -> "Vocab":
        counts = Counter(tok for s in sentences for tok in tokenize(s))
        toks = sorted(t for t, c in counts.items() if c >= min_freq)
        return cls(toks)

    def encode(self, sentence: str) -> list[int]:
        return [self.stoi.get(t, self.unk) for t in tokenize(sentence)]

    def decode(self, ids: Sequence[int]) -> list[str]:
        return [self.itos[i] for i in ids if 0 <= i < len(self.itos) and i != self.blank]

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.itos, f, ensure_ascii=False, indent=0)

    @classmethod
    def load(cls, path: str) -> "Vocab":
        with open(path, encoding="utf-8") as f:
            itos = json.load(f)
        v = cls([])
        v.itos = itos
        v.stoi = {t: i for i, t in enumerate(itos)}
        return v


def tokenize(sentence: str) -> list[str]:
    """Glosses in NIKL annotations are whitespace-separated Korean words."""
    return sentence.strip().split()


def ctc_greedy_decode(frame_ids: Sequence[int], blank: int = 0) -> list[int]:
    """Collapse repeats, then drop blanks: [a a _ a b b _] -> [a a b]."""
    out, prev = [], None
    for i in frame_ids:
        i = int(i)
        if i != prev and i != blank:
            out.append(i)
        prev = i
    return out
