"""Recognition metrics (pure Python)."""
from __future__ import annotations

from typing import Sequence


def edit_distance(ref: Sequence, hyp: Sequence) -> int:
    d = list(range(len(hyp) + 1))
    for i in range(1, len(ref) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(hyp) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (ref[i - 1] != hyp[j - 1]))
            prev, d[j] = d[j], cur
    return d[-1]


def wer(refs: Sequence[Sequence[str]], hyps: Sequence[Sequence[str]]) -> float:
    """Corpus-level word error rate (%), the standard metric for gloss recognition."""
    errs = sum(edit_distance(r, h) for r, h in zip(refs, hyps))
    total = sum(len(r) for r in refs)
    return 100.0 * errs / max(total, 1)


def sentence_accuracy(refs, hyps) -> float:
    return 100.0 * sum(list(r) == list(h) for r, h in zip(refs, hyps)) / max(len(refs), 1)
