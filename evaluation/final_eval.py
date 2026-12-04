"""Week 5 (#15) — final training check, test evaluation and comparison (Person 3).

Used from notebooks/week5/P3_week5_final_evaluation.ipynb. Four parts:

1. ``pre_test_checks``  — before touching test: the split is the one Person 1 audited (17,887 / 1,928 / 2,379),
   every final checkpoint was trained on it, her review candidates are not in test, hands are normalised.
2. ``run_test``         — scores a run on test ONCE. If the scores file already exists it is loaded, never
   recomputed, so re-running the notebook cannot "peek" at test again.
3. Analysis on the saved predictions (pure numpy, no GPU):
   * ``SentenceStats``      — per-sentence BLEU-4 / chrF2 statistics, the same formulas as sacreBLEU
                              (checked against sacreBLEU's corpus score every time, so they can't drift);
   * ``paired_bootstrap``   — is model B better than model A on the SAME test clips? (Koehn 2004)
   * ``marker_analysis``    — question ("?") and negation markers: the part of the sentence the face should carry;
   * ``nms_breakdown``      — scores on clips with / without NIKL non-manual-signal annotations.
4. Tables: ``settings_table`` (training settings of each run) and ``markdown_table``.
"""
from __future__ import annotations

import csv
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np

EXPECTED = {"train": 17887, "dev": 1928, "test": 2379}       # Person 1, Week 5 quality report
QUESTION = "?"
NEGATION = re.compile(r"(안\s|않|못|없|아니|말고|마세요|마십시오)")


# --------------------------------------------------------------------------------------------
# 1. Checks before the test set is used
# --------------------------------------------------------------------------------------------
def _rows(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def _id(r):
    return r.get("id") or r.get("sample_id")


def pre_test_checks(split_dir, run_dirs, review_csv=None):
    """Returns a list of (check, ok, detail). Stop if any ok is False."""
    from training.train_translation import split_fingerprint
    out = []
    split_dir = Path(split_dir)
    ids = {}
    for s, n in EXPECTED.items():
        name = "train.jsonl" if s == "train" else f"{s}.jsonl"
        rows = _rows(split_dir / name)
        ids[s] = {_id(r) for r in rows}
        out.append((f"{s} clips = {n} (Person 1's audit)", len(rows) == n, len(rows)))
    for a, b in (("train", "dev"), ("train", "test"), ("dev", "test")):
        shared = ids[a] & ids[b]
        out.append((f"no clip in both {a} and {b}", not shared, len(shared)))
    fp = split_fingerprint(split_dir)
    for d in map(Path, run_dirs):
        cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
        out.append((f"{d.name}: trained on this split", cfg["split_sha256"] == fp, cfg["split_sha256"][:12]))
        out.append((f"{d.name}: best.pt present", (d / "best.pt").exists(), ""))
        c = cfg["config"]
        out.append((f"{d.name}: hands normalised per frame (Person 1's pixel-scale warning)",
                    c["norm"] in ("frame", "frame_traj"), c["norm"]))
    cand = None
    if isinstance(review_csv, (str, Path)) and Path(review_csv).exists():
        with open(review_csv, encoding="utf-8-sig") as f:
            cand = {r["sample_id"] for r in csv.DictReader(f)}
    elif review_csv is not None and not isinstance(review_csv, (str, Path)):
        cand = set(review_csv)
    if cand:
        out.append(("Person 1's review candidates in test", not (cand & ids["test"]),
                    f"{len(cand & ids['test'])} of {len(cand)} (train/val only -> test unchanged)"))
    return out


# --------------------------------------------------------------------------------------------
# 2. Test evaluation, once
# --------------------------------------------------------------------------------------------
def test_tag(beam, length_penalty=1.0, no_repeat_ngram=0, use_face=None, split="test", face_shift=0,
             face_shift_control=False):
    tag = f"{split}_beam{beam}_lp{length_penalty}_ng{no_repeat_ngram}" + ("_noface" if use_face is False else "")
    if face_shift:
        tag += f"_faceshift{int(face_shift):+d}" + ("_edgectrl" if face_shift_control else "")
    return tag


def run_test(split_dir, run_dir, beam=5, length_penalty=1.0, no_repeat_ngram=0, use_face=None, face_dir=None,
             split="test", face_shift=0, face_shift_control=False):
    """Score once; afterwards always return the saved scores (no second look at test)."""
    from training.train_translation import evaluate_run
    run_dir = Path(run_dir)
    p = run_dir / f"{test_tag(beam, length_penalty, no_repeat_ngram, use_face, split, face_shift, face_shift_control)}_scores.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    kw = dict(face_shift=face_shift, face_shift_control=face_shift_control) if face_shift else {}
    return evaluate_run(split_dir, run_dir, split, beam, length_penalty, no_repeat_ngram,
                        face_dir=face_dir, use_face=use_face, **kw)


def load_records(run_dir, tag):
    recs = json.loads((Path(run_dir) / f"{tag}_predictions.json").read_text(encoding="utf-8"))
    return {r["id"]: (r["prediction"], r["reference"]) for r in recs}


# --------------------------------------------------------------------------------------------
# 3a. Per-sentence BLEU-4 / chrF2 statistics (sacreBLEU formulas; corpus score = f(sum of stats))
# --------------------------------------------------------------------------------------------
def _ngrams(seq, n):
    return Counter(tuple(seq[i:i + n]) if isinstance(seq, list) else seq[i:i + n] for i in range(len(seq) - n + 1))


def chrf_stats(hyp, ref, order=6):
    """sacreBLEU chrF, word_order 0, whitespace removed: [hyp n-grams, ref n-grams, matches] per order."""
    h, r = "".join(hyp.split()), "".join(ref.split())
    out = []
    for n in range(1, order + 1):
        hc, rc = _ngrams(h, n), _ngrams(r, n)
        out += [sum(hc.values()), sum(rc.values()), sum(min(c, rc[g]) for g, c in hc.items() if g in rc)]
    return out


def chrf_score(stats, order=6, beta=2.0):
    """sacreBLEU 2.x default (eps_smoothing=False): average P and R over orders with n-grams, then F-beta."""
    f = beta ** 2
    p_sum = r_sum = 0.0
    k = 0
    for i in range(order):
        nh, nr, m = stats[3 * i: 3 * i + 3]
        if nh > 0 and nr > 0:
            p_sum, r_sum, k = p_sum + m / nh, r_sum + m / nr, k + 1
    if k == 0:
        return 0.0
    p, r = p_sum / k, r_sum / k
    return 100 * (1 + f) * p * r / (f * p + r) if (p + r) > 0 else 0.0


def bleu_stats(hyp_tokens, ref_tokens, order=4):
    """[hyp len, ref len, correct_1..4, total_1..4]"""
    correct, total = [], []
    for n in range(1, order + 1):
        hc, rc = _ngrams(hyp_tokens, n), _ngrams(ref_tokens, n)
        correct.append(sum(min(c, rc[g]) for g, c in hc.items() if g in rc))
        total.append(max(len(hyp_tokens) - n + 1, 0))
    return [len(hyp_tokens), len(ref_tokens)] + correct + total


def bleu_score(stats, order=4):
    """sacreBLEU corpus BLEU, smooth='exp', effective_order=False."""
    hyp_len, ref_len = stats[0], stats[1]
    correct, total = stats[2:2 + order], stats[2 + order:2 + 2 * order]
    prec, smooth = [0.0] * order, 1.0
    for n in range(order):
        if total[n] == 0:
            break
        if correct[n] == 0:
            smooth *= 2
            prec[n] = 100.0 / (smooth * total[n])
        else:
            prec[n] = 100.0 * correct[n] / total[n]
    bp = 1.0 if hyp_len >= ref_len else (math.exp(1 - ref_len / hyp_len) if hyp_len > 0 else 0.0)
    return bp * math.exp(sum(math.log(p) if p > 0 else -9999999999 for p in prec) / order)


def _sacrebleu_tokenizer(name):
    from sacrebleu.metrics import BLEU
    b = BLEU(tokenize=name, lowercase=False, smooth_method="exp", effective_order=False)
    fn = getattr(b, "_preprocess_segment", None) or (lambda s: b.tokenizer(s.rstrip()))
    return b, (lambda s: fn(s).split())


class SentenceStats:
    """Per-sentence statistics for one system, aligned to a fixed list of clip ids.
    bleu_tokenize="ko-mecab" (the project setting) needs sacrebleu[ko]; None = chrF only."""

    def __init__(self, records, ids=None, bleu_tokenize="ko-mecab", verify=True):
        self.ids = list(ids if ids is not None else records)
        hyps = [records[i][0] for i in self.ids]
        refs = [records[i][1] for i in self.ids]
        self.hyps, self.refs = hyps, refs
        self.chrf = np.array([chrf_stats(h, r) for h, r in zip(hyps, refs)], dtype=np.float64)
        self.bleu = None
        if bleu_tokenize:
            b, tok = _sacrebleu_tokenizer(bleu_tokenize)
            self.bleu = np.array([bleu_stats(tok(h), tok(r)) for h, r in zip(hyps, refs)], dtype=np.float64)
        if verify:
            self._verify(bleu_tokenize)

    def _verify(self, bleu_tokenize):
        """The summed statistics must give exactly sacreBLEU's corpus score."""
        try:
            from sacrebleu.metrics import BLEU, CHRF
        except ImportError:
            return
        c = CHRF(char_order=6, word_order=0, beta=2, whitespace=False).corpus_score(self.hyps, [self.refs]).score
        assert abs(c - self.score("chrf")) < 1e-6, (c, self.score("chrf"))
        if self.bleu is not None:
            b = BLEU(tokenize=bleu_tokenize, lowercase=False, smooth_method="exp",
                     effective_order=False).corpus_score(self.hyps, [self.refs]).score
            assert abs(b - self.score("bleu4")) < 1e-6, (b, self.score("bleu4"))

    def metrics(self):
        return ["bleu4", "chrf"] if self.bleu is not None else ["chrf"]

    def _arr(self, metric):
        return self.bleu if metric == "bleu4" else self.chrf

    def score(self, metric, mask=None):
        a = self._arr(metric)
        s = (a if mask is None else a[mask]).sum(0)
        return bleu_score(s) if metric == "bleu4" else chrf_score(s)

    def scores_from_weights(self, metric, W):
        """W (n_samples, n_clips) bootstrap counts -> n_samples corpus scores."""
        sums = W @ self._arr(metric)
        f = bleu_score if metric == "bleu4" else chrf_score
        return np.array([f(s) for s in sums])


def paired_bootstrap(a: SentenceStats, b: SentenceStats, n=1000, seed=12345, mask=None):
    """B - A on the same clips, resampled with replacement n times (Koehn 2004).
    p = share of resamples where B is NOT better (one-sided)."""
    assert a.ids == b.ids, "both systems must be scored on the same clips in the same order"
    idx = np.arange(len(a.ids)) if mask is None else np.flatnonzero(mask)
    rng = np.random.default_rng(seed)
    W = np.zeros((n, len(a.ids)), dtype=np.float64)
    for k in range(n):
        W[k] = np.bincount(rng.choice(idx, size=len(idx)), minlength=len(a.ids))
    out = {}
    for m in a.metrics():
        sa, sb = a.scores_from_weights(m, W), b.scores_from_weights(m, W)
        d = sb - sa
        out[m] = {"A": a.score(m, mask), "B": b.score(m, mask), "B-A": b.score(m, mask) - a.score(m, mask),
                  "ci95": (float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))),
                  "p_B_not_better": float((np.sum(d <= 0) + 1) / (n + 1)), "clips": int(len(idx))}
    return out


# --------------------------------------------------------------------------------------------
# 3b. Markers the face should carry: questions and negation
# --------------------------------------------------------------------------------------------
def _prf(ref_has, hyp_has):
    tp = int(np.sum(ref_has & hyp_has)); fp = int(np.sum(~ref_has & hyp_has)); fn = int(np.sum(ref_has & ~hyp_has))
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"in_refs": int(ref_has.sum()), "in_outputs": int(hyp_has.sum()), "precision": p, "recall": r,
            "f1": 2 * p * r / (p + r) if p + r else 0.0, "agreement": float(np.mean(ref_has == hyp_has))}


def marker_flags(texts):
    return {"question": np.array([t.rstrip().endswith(QUESTION) for t in texts]),
            "negation": np.array([bool(NEGATION.search(t)) for t in texts])}


def marker_analysis(s: SentenceStats):
    ref, hyp = marker_flags(s.refs), marker_flags(s.hyps)
    return {m: _prf(ref[m], hyp[m]) for m in ref}


def mcnemar(correct_a, correct_b):
    """Exact McNemar test on per-clip right/wrong (two-sided). b = only A right, c = only B right."""
    b = int(np.sum(correct_a & ~correct_b)); c = int(np.sum(~correct_a & correct_b))
    n, k = b + c, min(b, c)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return {"only_A_right": b, "only_B_right": c, "p_two_sided": p}


def question_mcnemar(a: SentenceStats, b: SentenceStats):
    ref = marker_flags(a.refs)["question"]
    ca = marker_flags(a.hyps)["question"] == ref
    cb = marker_flags(b.hyps)["question"] == ref
    return mcnemar(ca, cb)


# --------------------------------------------------------------------------------------------
# 3c. NIKL non-manual-signal (nms) annotations
# --------------------------------------------------------------------------------------------
def nms_lookup(split_jsonl):
    """sample_id -> set of NIKL nms codes (splits/x8/*.jsonl keep the 'nms' field)."""
    return {_id(r): set(r.get("nms") or []) for r in _rows(split_jsonl)}


def nms_breakdown(stats: dict, nms: dict, min_clips=20):
    """stats: name -> SentenceStats (same ids). Score on clips with each nms code, any code, and none."""
    ids = next(iter(stats.values())).ids
    codes = Counter(c for i in ids for c in nms.get(i, ()))
    groups = {"no nms": np.array([not nms.get(i) for i in ids]),
              "any nms": np.array([bool(nms.get(i)) for i in ids])}
    for c, k in codes.most_common():
        if k >= min_clips:
            groups[f"nms {c}"] = np.array([c in nms.get(i, ()) for i in ids])
    rows = []
    for g, mask in groups.items():
        row = {"group": g, "clips": int(mask.sum())}
        for name, s in stats.items():
            for m in s.metrics():
                row[f"{name} {m}"] = s.score(m, mask)
        rows.append(row)
    return rows


# --------------------------------------------------------------------------------------------
# 4. Settings and tables
# --------------------------------------------------------------------------------------------
SETTING_KEYS = ["seed", "fusion", "face_norm", "face_dropout", "norm", "use_velocity", "augment", "encoder_dropout",
                "decoder_dropout", "hidden", "d_model", "decoder_layers", "heads", "ff_dim", "ctc_weight",
                "label_smoothing", "lr", "weight_decay", "warmup_epochs", "batch_size", "epochs", "early_patience",
                "lr_patience", "grad_clip", "max_frames", "max_len"]


def settings_table(run_dirs):
    rows = []
    for d in map(Path, run_dirs):
        cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
        hist = json.loads((d / "history.json").read_text(encoding="utf-8"))
        best = min(hist, key=lambda r: r["dev_loss"])
        row = {"run": d.name, **{k: cfg["config"].get(k) for k in SETTING_KEYS},
               "init": "ctc_b8_x8" if cfg["config"].get("init_from_ctc") else "random",
               "parameters": cfg["parameters"], "train clips": cfg["train_clips"], "dev clips": cfg["dev_clips"],
               "epochs run": len(hist), "best epoch": best["epoch"], "best dev CE": round(best["dev_loss"], 4),
               "s/epoch": round(float(np.median([r["seconds"] for r in hist])), 0), "device": cfg["device"],
               "torch": cfg["torch_version"]}
        rows.append(row)
    return rows


def welch_t(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    se = math.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    return (b.mean() - a.mean()) / se if se > 1e-9 else float("nan")


def mean_sd(xs):
    xs = np.asarray(xs, float)
    return f"{xs.mean():.2f} ± {xs.std(ddof=1):.2f}" if len(xs) > 1 else f"{xs.mean():.2f}"


def markdown_table(rows, cols=None, fmt="{:.2f}"):
    cols = cols or list(rows[0])
    cell = lambda v: fmt.format(v) if isinstance(v, float) else str(v)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(cell(r.get(c, "")) for c in cols) + " |" for r in rows]
    return "\n".join(lines)
