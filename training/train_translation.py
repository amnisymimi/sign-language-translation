"""Week 3 (#9) — train / evaluate the sign-to-Korean translation model.
Week 4 (#12) — the same script trains the hand + face fusion model: set Config.fusion and Config.face_dir
(defaults = Week 3 hands-only model, so Week 3 runs and checkpoints are unchanged).

    HandEncoder (Week 2)  ->  memory (B, T/4, 256)  ->  TranslationDecoder  ->  Korean characters
                                    \\-> CTC gloss head (auxiliary loss, Camgoz et al. 2020)

Data: the CTC split folders (``ctc_splits_b8_x8`` = final 8-part split). Each row has ``npz``, ``gloss`` and
``text``, so one dataset feeds both losses. Features are exactly the Week 2 ones (trimmed clips,
norm="frame", velocity, 170 values per frame).

Used from notebooks/week3/P3_week3_translation_decoder.ipynb; can also be imported directly:
    from training.train_translation import Config, train, evaluate_run, decode_sweep
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import re
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from features.manual.hand_features import augment, feature_dim, hand_features, load_hands, temporal_subsample
from features.nonmanual.face_features import face_coverage, face_path, load_face, shift_face
from features.nonmanual.nuhaa_inputs import FACIAL_DIM, MANUAL_DIM, nuhaa_clip
from models.decoder.translation_decoder import (PAD, CharTokenizer, SignTranslationModel, beam_search,
                                                greedy_decode, normalize_text, shift_targets,
                                                translation_loss)
from models.encoders.hand_encoder import HandEncoder
from models.encoders.multimodal_encoder import MultimodalEncoder
from models.encoders.nuhaa_encoder import NuhaaPipelineEncoder

SPLITS = ("train", "dev", "test")


# --------------------------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------------------------
@dataclass
class Config:
    # encoder (same as Week 2 CTC model, so a CTC checkpoint can initialise it)
    hidden: int = 256
    lstm_layers: int = 2
    encoder_dropout: float = 0.3
    # decoder
    d_model: int = 256
    decoder_layers: int = 3
    heads: int = 4
    ff_dim: int = 1024
    decoder_dropout: float = 0.3
    # losses
    ctc_weight: float = 1.0          # 0 = no gloss supervision (plain encoder-decoder)
    label_smoothing: float = 0.1     # training only; val loss is always plain cross-entropy
    # optimisation
    lr: float = 5e-4
    weight_decay: float = 1e-4
    warmup_epochs: float = 1.0       # linear LR warm-up (Transformer layers are unstable without it)
    batch_size: int = 16
    epochs: int = 60
    lr_patience: int = 3             # halve LR after this many epochs without val-loss gain
    early_patience: int = 8          # stop after this many
    grad_clip: float = 1.0
    # data
    max_frames: int = 400
    use_velocity: bool = True
    norm: str = "frame"
    augment: bool = True
    max_len: int = 120               # generated characters (b8 x8 train: max 98, p99 49; dev max 69)
    decode_every: int = 1            # greedy-decode dev every N epochs (always on a new best); 2-3 saves time
    # init
    init_from_ctc: str = ""          # path to a Week 2 CTC best.pt (encoder weights; CTC head too if vocab matches)
    bleu_tokenize: str = "ko-mecab"
    seed: int = 42
    # Week 4: face stream + fusion. fusion="none" = Week 3 hands-only model (default).
    fusion: str = "none"             # "none" | "cross_attention" (Person 2's module) | "concat"
    fusion_level: str = "mid"        # "mid" = on encoded streams (T/4) | "early" = on raw frames (T), then one encoder
                                     # | "nuhaa" = version 2: Person 2's alignment + her module as written (fusion="cross_attention")
    nuhaa_post: str = "none"         # version 2 only: "none" = fused frames straight to the decoder | "encoder" = TConv + BiLSTM first
    face_dir: str = ""               # trimmed face NPZs (trim_face_to_hand.py output), <video_id>.npz
    face_hidden: int = 128           # face encoder width (29 face values: much smaller input than 170)
    fusion_dim: int = 256            # = hidden, so the decoder gets the same width as in Week 3
    fusion_heads: int = 4
    fusion_dropout: float = 0.1      # Person 2's value
    use_face: bool = True            # False = same fusion model with the face masked out (control)
    # Week 4 fixes against signer-specific face shortcuts (defaults = the first Week 4 runs)
    face_norm: str = "none"          # "clip" = subtract each clip's mean face (keeps movements, drops identity)
    face_dropout: float = 0.0        # training only: hide the face for this share of whole clips
    fusion_gate_bias: Optional[float] = None   # cross-attention only: e.g. 2.0 = gate starts mostly on hands
    # Week 5 (#15) timing test, evaluation only: move the face k frames against the hands (no retraining)
    face_shift: int = 0              # +k = face k frames LATER than the hands (hands early); -k = face earlier (hands late)
    face_shift_control: bool = False # True = no shift, only hide the same |k| edge frames a shift would lose


# --------------------------------------------------------------------------------------------
# Gloss vocabulary for the CTC head (same rules as Week 2: split on "/", index 0 = blank)
# --------------------------------------------------------------------------------------------
def gloss_tokens(gloss):
    return [t for t in (p.strip() for p in gloss.split("/")) if t]


class GlossVocab:
    def __init__(self, itos):
        if itos[:2] != ["<blank>", "<unk>"]:
            raise ValueError("gloss vocabulary must start with <blank>, <unk>")
        self.itos = list(itos)
        self.stoi = {t: i for i, t in enumerate(self.itos)}

    def __len__(self):
        return len(self.itos)

    @classmethod
    def build(cls, glosses):
        return cls(["<blank>", "<unk>"] + sorted({t for g in glosses for t in gloss_tokens(g)}))

    def encode(self, gloss):
        return [self.stoi.get(t, 1) for t in gloss_tokens(gloss)]

    def decode(self, ids):
        return [self.itos[i] for i in ids if 0 < i < len(self.itos)]

    def save(self, path):
        Path(path).write_text(json.dumps(self.itos, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))


def ctc_greedy(frame_ids):
    out, prev = [], None
    for i in frame_ids:
        if i != prev and i != 0:
            out.append(i)
        prev = i
    return out


def edit_distance(ref, hyp):
    d = list(range(len(hyp) + 1))
    for i in range(1, len(ref) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(hyp) + 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (ref[i - 1] != hyp[j - 1]))
    return d[-1]


def wer(refs, hyps):
    return 100.0 * sum(edit_distance(r, h) for r, h in zip(refs, hyps)) / max(sum(len(r) for r in refs), 1)


# --------------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------------
def read_split(path):
    rows = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    for r in rows:
        for key in ("id", "npz", "gloss", "text"):
            if not str(r.get(key, "")).strip():
                raise ValueError(f"{path}: row {r.get('id')} has no {key!r}")
    return rows


def split_fingerprint(split_dir):
    h = hashlib.sha256()
    for s in SPLITS:
        p = Path(split_dir) / f"{s}.jsonl"
        if p.exists():
            h.update(p.read_bytes())
    return h.hexdigest()


def audit(parts):
    """No signer and no Korean sentence may appear in two splits."""
    report = {}
    for a, b in (("train", "dev"), ("train", "test"), ("dev", "test")):
        if a in parts and b in parts:
            sa = {r.get("signer") for r in parts[a]} & {r.get("signer") for r in parts[b]}
            ta = {normalize_text(r["text"]) for r in parts[a]} & {normalize_text(r["text"]) for r in parts[b]}
            report[f"{a}_{b}"] = {"shared_signers": sorted(map(str, sa)), "shared_sentences": len(ta)}
            if sa:
                raise ValueError(f"signers in both {a} and {b}: {sorted(sa)}")
    return report


class SignTextDataset(Dataset):
    def __init__(self, rows, tokenizer, gloss_vocab, config, train=False):
        self.rows, self.tok, self.gv, self.c, self.train = rows, tokenizer, gloss_vocab, config, train

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        if self.c.fusion_level == "nuhaa":
            return self._item(r, self._nuhaa_x(r))
        coords, valid = load_hands(r["npz"])
        rot, zoom = 0.0, 1.0
        if self.c.fusion == "none":
            if self.train and self.c.augment:
                coords, valid, rot, zoom = augment(coords, valid)
            x = hand_features(coords, valid, self.c.use_velocity, self.c.norm, rot, zoom)
        else:
            # face row t = hand row t; augmentation picks the same frames for both streams
            face = load_face(face_path(self.c.face_dir, r["id"]), len(coords), self.c.face_norm)
            if self.c.face_shift:
                face = shift_face(face, self.c.face_shift, self.c.face_shift_control)
            if self.train and self.c.augment:
                coords, valid, rot, zoom, idx = augment(coords, valid, return_index=True)
                face = face[idx]
            if self.train and self.c.face_dropout > 0 and np.random.random() < self.c.face_dropout:
                face = np.zeros_like(face)                 # whole clip without face (flag 0 -> gate 1)
            x = np.concatenate([hand_features(coords, valid, self.c.use_velocity, self.c.norm, rot, zoom),
                                face], axis=1)
        return self._item(r, x)

    def _nuhaa_x(self, r):
        """Version 2: Person 2's alignment on the trimmed hand + face files -> (T, 173)."""
        x, _ = nuhaa_clip(r["npz"], face_path(self.c.face_dir, r["id"]))
        if self.train and self.c.augment:                  # speed only (the same frames for every column)
            T = len(x)
            x = x[np.linspace(0, T - 1, max(4, int(T * np.random.uniform(0.8, 1.2)))).round().astype(int)]
        if self.train and self.c.face_dropout > 0 and np.random.random() < self.c.face_dropout:
            x = x.copy()
            x[:, MANUAL_DIM:MANUAL_DIM + FACIAL_DIM] = 0.0
            x[:, MANUAL_DIM + FACIAL_DIM + 1] = 0.0        # facial valid -> False (gate 1)
        return x

    def _item(self, r, x):
        x = temporal_subsample(x, self.c.max_frames)       # same rows for hands and face
        return {"id": r["id"], "x": torch.from_numpy(x), "text": normalize_text(r["text"]),
                "target": torch.tensor(self.tok.encode(r["text"]), dtype=torch.long),
                "gloss": torch.tensor(self.gv.encode(r["gloss"]) if self.gv else [], dtype=torch.long),
                "gloss_ref": gloss_tokens(r["gloss"])}


def collate(batch):
    return {"ids": [b["id"] for b in batch],
            "x": pad_sequence([b["x"] for b in batch], batch_first=True),
            "x_lens": torch.tensor([len(b["x"]) for b in batch]),
            "target": pad_sequence([b["target"] for b in batch], batch_first=True, padding_value=PAD),
            "gloss": pad_sequence([b["gloss"] for b in batch], batch_first=True, padding_value=0)
            if any(len(b["gloss"]) for b in batch) else torch.zeros(len(batch), 1, dtype=torch.long),
            "gloss_lens": torch.tensor([len(b["gloss"]) for b in batch]),
            "texts": [b["text"] for b in batch], "gloss_refs": [b["gloss_ref"] for b in batch]}


def make_loader(rows, tok, gv, config, train=False):
    g = torch.Generator().manual_seed(config.seed)
    return DataLoader(SignTextDataset(rows, tok, gv, config, train), batch_size=config.batch_size,
                      shuffle=train, collate_fn=collate, generator=g, num_workers=0)


# --------------------------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------------------------
def build_model(config, vocab_size, gloss_vocab_size):
    hand_dim = feature_dim(config.use_velocity, config.norm)
    if config.fusion == "none":
        encoder, encoder_dim = HandEncoder(hand_dim, config.hidden, config.lstm_layers, config.encoder_dropout), config.hidden
    elif config.fusion_level == "nuhaa":
        if config.fusion != "cross_attention" or config.face_norm != "none" or config.fusion_gate_bias is not None:
            raise ValueError("version 2 (fusion_level='nuhaa') is Person 2's module as written: use "
                             "fusion='cross_attention' and leave face_norm / fusion_gate_bias at their defaults")
        encoder = NuhaaPipelineEncoder(config.fusion_dim, config.fusion_heads, config.fusion_dropout, config.nuhaa_post,
                                       config.hidden, config.lstm_layers, config.encoder_dropout, config.use_face)
        encoder_dim = encoder.out_dim
    else:
        n_pos = 84 * (2 if config.norm == "both" else 1)          # hand features: positions, then 2 hand flags
        encoder = MultimodalEncoder(hand_dim, config.hidden, config.face_hidden, config.lstm_layers,
                                    config.encoder_dropout, config.fusion, config.fusion_dim,
                                    config.fusion_heads, config.fusion_dropout, config.use_face,
                                    config.fusion_level, hand_flag_cols=(n_pos, n_pos + 2),
                                    gate_bias=config.fusion_gate_bias)
        encoder_dim = encoder.out_dim
    return SignTranslationModel(
        encoder, encoder_dim, vocab_size,
        gloss_vocab_size=gloss_vocab_size if config.ctc_weight > 0 else None,
        d_model=config.d_model, layers=config.decoder_layers, heads=config.heads,
        ff_dim=config.ff_dim, dropout=config.decoder_dropout, max_len=1024)


def init_from_ctc(model, ctc_path, gloss_vocab):
    """Copy the Week 2 CTC encoder; also the CTC classifier if the gloss vocabulary is identical."""
    multi = isinstance(model.encoder, (MultimodalEncoder, NuhaaPipelineEncoder))
    target = model.encoder.hand if multi else model.encoder        # Week 4: hand branch
    if target is None:
        raise ValueError("early fusion / version 2 has no separate hand encoder, so it cannot start from a CTC checkpoint; "
                         "train it from scratch (init_from_ctc='') and compare with w3_hand_noctc")
    ck = torch.load(ctc_path, map_location="cpu")
    state = ck["model"]
    enc = {k[len("encoder."):]: v for k, v in state.items() if k.startswith("encoder.")}
    own = target.state_dict()
    widened = []
    for k, v in enc.items():
        # input features added after the CTC model was trained (e.g. norm="frame_traj": 170 -> 176):
        # copy the old input columns, start the new ones at 0 so the model begins exactly as the CTC encoder
        if k in own and v.dim() == 2 and own[k].shape[0] == v.shape[0] and own[k].shape[1] > v.shape[1]:
            w = torch.zeros_like(own[k])
            w[:, :v.shape[1]] = v
            enc[k] = w
            widened.append(f"{k} {tuple(v.shape)} -> {tuple(w.shape)}")
    target.load_state_dict(enc)
    msg = (f"{'hand encoder' if target is not model.encoder else 'encoder'} initialised from {ctc_path} "
           f"(epoch {ck.get('epoch')})")
    if widened:
        msg += "; new input columns start at 0: " + ", ".join(widened)
    vocab_file = Path(ctc_path).parent / "vocab.json"
    if target is not model.encoder:
        msg += "; CTC head not copied (it would sit on fused features, not on the hand encoder)"
    elif model.ctc_head is not None and vocab_file.exists():
        if json.loads(vocab_file.read_text(encoding="utf-8")) == gloss_vocab.itos:
            model.ctc_head.weight.data.copy_(state["classifier.weight"])
            model.ctc_head.bias.data.copy_(state["classifier.bias"])
            msg += "; CTC head copied (same gloss vocabulary)"
        else:
            msg += "; CTC head NOT copied (gloss vocabulary differs)"
    print(msg)


# --------------------------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------------------------
LOOP = re.compile(r"(.{2,}?)\1{2,}")      # a unit of >= 2 characters repeated 3+ times in a row


def score_texts(predictions, references, bleu_tokenize="ko-mecab"):
    """Same settings as Week 1: corpus BLEU-4 (ko-mecab, exp smoothing) + chrF2 (char order 6)."""
    import sacrebleu
    from sacrebleu.metrics import BLEU, CHRF
    try:
        bleu = BLEU(tokenize=bleu_tokenize, lowercase=False, smooth_method="exp", effective_order=False)
    except Exception as e:
        raise RuntimeError('ko-mecab unavailable: pip install "sacrebleu[ko]" or Config(bleu_tokenize="char")') from e
    chrf = CHRF(char_order=6, word_order=0, beta=2, whitespace=False)
    b, c = bleu.corpus_score(predictions, [references]), chrf.corpus_score(predictions, [references])
    return {"bleu4": b.score, "chrf": c.score, "bleu_signature": str(bleu.get_signature()),
            "chrf_signature": str(chrf.get_signature()), "sacrebleu_version": sacrebleu.__version__}


def variety(predictions, references):
    counts = Counter(predictions)
    top = counts.most_common(1)[0] if counts else ("", 0)
    return {"different_outputs": len(counts), "most_common_count": top[1], "most_common": top[0],
            "repetition_loops": sum(bool(LOOP.search(p)) for p in predictions),
            "empty_outputs": sum(not p for p in predictions),
            "length_ratio": sum(map(len, predictions)) / max(sum(map(len, references)), 1)}


@torch.no_grad()
def evaluate(model, loader, tok, gv, config, device, beam=1, length_penalty=1.0, no_repeat_ngram=0,
             decode=True):
    """decode=False: losses and gloss WER only (fast)."""
    model.eval()
    ce_sum, n_tok, ctc_sum, n_b = 0.0, 0, 0.0, 0
    preds, refs, ids, g_refs, g_hyps, unfinished = [], [], [], [], [], 0
    for b in loader:
        x, x_lens = b["x"].to(device), b["x_lens"].to(device)
        tin, tout = shift_targets(b["target"].to(device))
        memory, lens, pad = model.encode(x, x_lens)
        s, n = translation_loss(model.decoder(memory, pad, tin), tout, reduction="sum")
        ce_sum, n_tok = ce_sum + float(s), n_tok + n
        if model.ctc_head is not None:
            ctc_logits = model.ctc_head(memory)
            ctc_sum += float(model.ctc_loss(ctc_logits, lens, b["gloss"].to(device), b["gloss_lens"].to(device)))
            n_b += 1
            best = ctc_logits.argmax(-1).cpu()
            g_hyps += [gv.decode(ctc_greedy(best[i, :lens[i]].tolist())) for i in range(len(best))]
            g_refs += b["gloss_refs"]
        if not decode:
            continue
        if beam == 1:
            tokens, done = greedy_decode(model.decoder, memory, pad, config.max_len, no_repeat_ngram)
            seqs = tokens.cpu().tolist()
            unfinished += int((~done).sum())
        else:
            seqs = beam_search(model.decoder, memory, pad, beam, config.max_len, length_penalty, no_repeat_ngram)
            unfinished += sum(1 for q in seqs if not q or q[-1] != tok.eos)
        preds += [tok.decode(q) for q in seqs]
        refs += b["texts"]
        ids += b["ids"]
    scores = {"loss": ce_sum / max(n_tok, 1), "perplexity": math.exp(min(ce_sum / max(n_tok, 1), 50))}
    if decode:
        scores.update(score_texts(preds, refs, config.bleu_tokenize))
        scores.update(variety(preds, refs))
        scores["hit_max_len"] = unfinished
    if n_b:
        scores["ctc_loss"] = ctc_sum / n_b
        scores["gloss_wer"] = wer(g_refs, g_hyps)
    records = [{"id": i, "prediction": p, "reference": r} for i, p, r in zip(ids, preds, refs)]
    return scores, records


# --------------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------------
def _device(device):
    return torch.device(("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device)


def _write(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def train(split_dir, output, config=None, device="auto", limit=None):
    """Checkpoint = lowest val cross-entropy (decided in Week 2: val BLEU is too noisy at BLEU < 10).
    LR halving and early stopping follow the same val loss. Run folders are never overwritten."""
    config = config or Config()
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"{output} exists; choose a new run name (runs are never overwritten)")
    random.seed(config.seed); np.random.seed(config.seed); torch.manual_seed(config.seed)
    device = _device(device)
    parts = {s: read_split(Path(split_dir) / f"{s}.jsonl") for s in ("train", "dev")}
    if limit:
        parts = {k: v[:limit] for k, v in parts.items()}
    split_audit = audit(parts)
    coverage = None
    if config.fusion != "none":
        if not config.face_dir or not Path(config.face_dir).is_dir():
            raise FileNotFoundError(f"fusion={config.fusion!r} needs Config.face_dir (trimmed face NPZs), got {config.face_dir!r}")
        coverage = {s: face_coverage(config.face_dir, [r["id"] for r in rows]) for s, rows in parts.items()}
        print("face files:", {s: f"{c['with_face_file']}/{c['clips']}" for s, c in coverage.items()})
        if any(c["missing_face_file"] for c in coverage.values()):
            print("WARNING: clips without a face file are kept with hands only (gate forced to 1)")
    tok = CharTokenizer.fit(r["text"] for r in parts["train"])
    gv = GlossVocab.build(r["gloss"] for r in parts["train"])
    model = build_model(config, len(tok), len(gv)).to(device)
    if config.init_from_ctc:
        init_from_ctc(model, config.init_from_ctc, gv)
    n_params = sum(p.numel() for p in model.parameters())
    n_dec = sum(p.numel() for p in model.decoder.parameters())

    train_dl = make_loader(parts["train"], tok, gv, config, train=True)
    dev_dl = make_loader(parts["dev"], tok, gv, config)
    opt = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=config.lr_patience)
    warmup = max(1, round(config.warmup_epochs * len(train_dl)))

    output.mkdir(parents=True)
    tok.save(output / "tokenizer.json")
    gv.save(output / "gloss_vocab.json")
    _write(output / "config.json", dict(
        config=asdict(config), split_dir=str(split_dir), split_sha256=split_fingerprint(split_dir),
        limit=limit, device=str(device), parameters=n_params, decoder_parameters=n_dec,
        vocab_size=len(tok), gloss_vocab_size=len(gv), train_clips=len(parts["train"]),
        dev_clips=len(parts["dev"]), dev_unk_char_rate=tok.unk_rate(r["text"] for r in parts["dev"]),
        split_audit=split_audit, face_coverage=coverage, torch_version=str(torch.__version__),
        checkpoint_rule="lowest dev cross-entropy (no label smoothing)",
        lr_and_early_stopping="dev cross-entropy"))
    print(f"{n_params:,} parameters (decoder {n_dec:,}) | train {len(parts['train'])} | dev {len(parts['dev'])} | "
          f"chars {len(tok)} | glosses {len(gv)} | ctc_weight {config.ctc_weight} | {device}")

    best, stale, step, history = math.inf, 0, 0, []
    for epoch in range(1, config.epochs + 1):
        model.train()
        t0, sums = time.time(), Counter()
        for b in train_dl:
            step += 1
            if step <= warmup:
                for g in opt.param_groups:
                    g["lr"] = config.lr * step / warmup
            x, x_lens = b["x"].to(device), b["x_lens"].to(device)
            tin, tout = shift_targets(b["target"].to(device))
            out = model(x, x_lens, tin)
            ce = translation_loss(out["logits"], tout, config.label_smoothing)
            loss = ce
            if model.ctc_head is not None:
                ctc = model.ctc_loss(out["ctc_logits"], out["memory_lens"], b["gloss"].to(device),
                                     b["gloss_lens"].to(device))
                loss = ce + config.ctc_weight * ctc
                sums["ctc"] += ctc.item()
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at epoch {epoch}, step {step}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            opt.step()
            sums["ce"] += ce.item(); sums["n"] += 1
        lr_used = opt.param_groups[0]["lr"]
        dev, _ = evaluate(model, dev_dl, tok, gv, config, device, decode=False)
        if step > warmup:
            plateau.step(dev["loss"])
        improved = dev["loss"] < best - 1e-4
        if improved or epoch % config.decode_every == 0:
            dev, records = evaluate(model, dev_dl, tok, gv, config, device)
        row = dict(epoch=epoch, train_ce_smoothed=sums["ce"] / sums["n"],
                   train_ctc=sums["ctc"] / sums["n"] if model.ctc_head is not None else None,
                   lr=lr_used, seconds=round(time.time() - t0, 1), saved=improved,
                   **{f"dev_{k}": v for k, v in dev.items() if "signature" not in k and k != "most_common"})
        history.append(row)
        _write(output / "history.json", history)
        print(f"Epoch {epoch:3d}: train_ce={row['train_ce_smoothed']:.3f}"
              + (f" ctc={row['train_ctc']:.3f}" if row["train_ctc"] is not None else "")
              + f" | dev_ce={dev['loss']:.3f}"
              + (f" BLEU4={dev['bleu4']:.2f} chrF2={dev['chrf']:.2f}" if "bleu4" in dev else "")
              + (f" glossWER={dev['gloss_wer']:.1f}" if "gloss_wer" in dev else "")
              + (f" | outputs={dev['different_outputs']} loops={dev['repetition_loops']}" if "bleu4" in dev else "")
              + f" | lr={lr_used:.1e} | {row['seconds']:.0f}s" + (" *" if improved else ""))
        if improved:
            best, stale = dev["loss"], 0
            torch.save({"model": model.state_dict(), "config": asdict(config), "tokens": tok.tokens,
                        "gloss_itos": gv.itos, "epoch": epoch, "dev": dev,
                        "split_sha256": split_fingerprint(split_dir)}, output / "best.pt")
            _write(output / "best_dev_predictions.json", records)
        else:
            stale += 1
            if stale >= config.early_patience:
                print(f"Early stop: dev loss not improving for {config.early_patience} epochs")
                break
    for r in records[:3]:
        print(f"  ref: {r['reference']}\n  hyp: {r['prediction']}")
    print(f"Best checkpoint: dev cross-entropy {best:.4f} -> {output / 'best.pt'}")
    return output


def load_run(run_dir, device="auto", face_dir=None, use_face=None, face_shift=0, face_shift_control=False):
    """face_dir: new location of the face NPZs if they moved. use_face=False: score a fusion model with
    the face masked out (ablation without retraining). face_shift=k: move the face k frames against the
    hands (+k = face later); face_shift_control=True: only hide the edge frames that shift would lose."""
    device = _device(device)
    ck = torch.load(Path(run_dir) / "best.pt", map_location=device)
    config = Config(**ck["config"])
    if face_dir is not None:
        config.face_dir = str(face_dir)
    tok, gv = CharTokenizer(ck["tokens"]), GlossVocab(ck["gloss_itos"])
    model = build_model(config, len(tok), len(gv)).to(device)
    model.load_state_dict(ck["model"])
    if use_face is not None:
        if config.fusion == "none":
            raise ValueError("use_face only applies to fusion models")
        model.encoder.use_face = config.use_face = bool(use_face)
    if face_shift:
        if config.fusion == "none":
            raise ValueError("face_shift only applies to fusion models")
        config.face_shift, config.face_shift_control = int(face_shift), bool(face_shift_control)
    return model.eval(), config, tok, gv, ck, device


def shift_tag(face_shift=0, face_shift_control=False):
    if not face_shift:
        return ""
    return f"_faceshift{int(face_shift):+d}" + ("_edgectrl" if face_shift_control else "")


def evaluate_run(split_dir, run_dir, split="dev", beam=1, length_penalty=1.0, no_repeat_ngram=0,
                 device="auto", allow_split_change=False, face_dir=None, use_face=None, face_shift=0,
                 face_shift_control=False):
    """Score a finished run. Use split="test" ONCE, after every choice (incl. decoding) is fixed on dev."""
    model, config, tok, gv, ck, device = load_run(run_dir, device, face_dir, use_face, face_shift, face_shift_control)
    if split_fingerprint(split_dir) != ck["split_sha256"] and not allow_split_change:
        raise ValueError("split files changed since training")
    rows = read_split(Path(split_dir) / f"{split}.jsonl")
    scores, records = evaluate(model, make_loader(rows, tok, gv, config), tok, gv, config, device,
                               beam, length_penalty, no_repeat_ngram)
    tag = f"{split}_beam{beam}_lp{length_penalty}_ng{no_repeat_ngram}" + ("_noface" if use_face is False else "") \
        + shift_tag(face_shift, face_shift_control)
    scores.update(face_shift=int(face_shift), face_shift_control=bool(face_shift_control),
                  use_face=config.use_face if config.fusion != "none" else None, split=split, clips=len(rows), checkpoint_epoch=ck["epoch"], beam=beam,
                  length_penalty=length_penalty, no_repeat_ngram=no_repeat_ngram)
    _write(Path(run_dir) / f"{tag}_scores.json", scores)
    _write(Path(run_dir) / f"{tag}_predictions.json", records)
    print(f"{tag}: BLEU-4 {scores['bleu4']:.2f} | chrF2 {scores['chrf']:.2f} | outputs {scores['different_outputs']} "
          f"| loops {scores['repetition_loops']} | len ratio {scores['length_ratio']:.2f}")
    return scores


def decode_sweep(split_dir, run_dir, beams=(1, 3, 5), length_penalties=(0.6, 1.0), ngrams=(0, 4)):
    """Choose the decoding setting on DEV only."""
    results = []
    for beam in beams:
        for lp in (length_penalties if beam > 1 else (1.0,)):
            for ng in ngrams:
                s = evaluate_run(split_dir, run_dir, "dev", beam, lp, ng)
                results.append({k: s[k] for k in ("beam", "length_penalty", "no_repeat_ngram", "bleu4", "chrf",
                                                  "different_outputs", "repetition_loops", "length_ratio")})
    _write(Path(run_dir) / "decode_sweep_dev.json", results)
    best = max(results, key=lambda r: (round(r["bleu4"], 2), r["chrf"]))
    print("best on dev:", best)
    return results


@torch.no_grad()
def fusion_report(split_dir, run_dir, split="dev", device="auto", face_dir=None):
    """How much does a trained fusion model use the face? (dev only)
      * gate: G in F = G*hand + (1-G)*face, averaged over steps where the face is valid
        (1 = hands only, 0 = face only). Only for fusion="cross_attention".
      * face ablation: the same model scored with the face masked out (no retraining).
        A large drop = the model relies on the face; no drop = the face is ignored."""
    model, config, tok, gv, ck, device = load_run(run_dir, device, face_dir)
    rows = read_split(Path(split_dir) / f"{split}.jsonl")
    gates, face_steps, steps = [], 0, 0
    for b in make_loader(rows, tok, gv, config):
        model.encode(b["x"].to(device), b["x_lens"].to(device))
        last = model.encoder.last
        steps += int(last["seq_valid"].sum())
        face_steps += int(last["face_valid"].sum())
        if last["gate"] is not None and bool(last["face_valid"].any()):
            gates.append(last["gate"][last["face_valid"]].float().mean(-1).cpu())
    report = {"run": str(run_dir), "split": split, "fusion": config.fusion,
              "steps_with_face": face_steps / max(steps, 1)}
    if gates:
        g = torch.cat(gates)
        report.update(gate_mean=float(g.mean()), gate_p10=float(g.quantile(0.1)), gate_p90=float(g.quantile(0.9)))
    with_face = evaluate_run(split_dir, run_dir, split, device=device, face_dir=face_dir)
    without = evaluate_run(split_dir, run_dir, split, device=device, face_dir=face_dir, use_face=False)
    for k in ("loss", "bleu4", "chrf"):
        report[f"{k}_with_face"], report[f"{k}_face_masked"] = with_face[k], without[k]
    _write(Path(run_dir) / f"fusion_report_{split}.json", report)
    print(json.dumps(report, indent=2))
    return report


# --------------------------------------------------------------------------------------------
# Dummy data (pipeline check on CPU) — same generator as the Week 2 notebook
# --------------------------------------------------------------------------------------------
DUMMY_GLOSSES = ["나", "너", "학교", "가다", "오다", "먹다", "밥", "물", "좋다", "싫다",
                 "친구", "집", "어디", "언제", "병원", "아프다", "고맙다", "괜찮다", "오늘", "내일"]


def make_dummy_split(out_dir, n=400, signers=10, seed=0):
    """Learnable synthetic NPZs (each gloss = its own hand shape + motion) and train/dev/test.jsonl
    (signers S00–S07 / S08 / S09). Text = glosses joined by spaces, so the target is learnable."""
    out_dir = Path(out_dir)
    if out_dir.exists():
        raise FileExistsError(f"{out_dir} exists")
    (out_dir / "npz").mkdir(parents=True)
    rng = np.random.default_rng(seed)
    base = rng.normal(0, 0.6, size=(21, 2))
    templates = {}
    for g in DUMMY_GLOSSES:
        T = rng.integers(10, 18)
        shape = base + rng.normal(0, 0.35, size=(2, 21, 2))
        shape[:, 0], shape[:, 9] = 0.0, [0.0, -1.0]
        t = np.linspace(0, 2 * np.pi * rng.uniform(0.5, 2.0), T)[:, None, None, None]
        traj = shape[None] + rng.normal(0, 0.3, size=(2, 21, 2))[None] * np.sin(t)
        traj[:, :, 0] = 0.0
        templates[g] = traj
    rows = {s: [] for s in SPLITS}
    for i in range(n):
        gl = list(rng.choice(DUMMY_GLOSSES, size=rng.integers(2, 6)))
        rel = np.concatenate([np.concatenate([templates[g], np.repeat(templates[g][-1:], rng.integers(2, 5), 0)])
                              for g in gl])
        rel = rel + rng.normal(0, 0.05, size=rel.shape)
        T = len(rel)
        wrists = np.array([[800, 700], [1100, 700]]) + rng.normal(0, 40, size=(2, 2))
        xy = rel * rng.uniform(30, 60) + wrists[None, :, None, :] + np.cumsum(rng.normal(0, 2, (T, 2, 1, 2)), 0)
        conf = rng.uniform(0.5, 1.0, size=(T, 2, 21, 1))
        kp = np.concatenate([xy, conf], -1).astype(np.float32)
        vid, signer = f"DUMMY{i:05d}", f"S{i % signers:02d}"
        path = out_dir / "npz" / f"{vid}.npz"
        np.savez_compressed(path, hand_keypoints=kp, hand_valid=kp[..., 2] >= 0.3)
        split = "test" if signer == f"S{signers - 1:02d}" else "dev" if signer == f"S{signers - 2:02d}" else "train"
        rows[split].append({"id": vid, "npz": str(path.resolve()), "gloss": "/".join(gl),
                            "text": " ".join(gl), "signer": signer})
    for s, rs in rows.items():
        (out_dir / f"{s}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rs),
                                            encoding="utf-8")
        print(f"{s}: {len(rs)} clips")
    return out_dir


QUESTION = "질문"           # dummy marker that only the face shows


def make_dummy_face_split(out_dir, n=400, signers=10, seed=0):
    """Week 4 dummy data where part of the sentence is visible ONLY in the face.

    Hands: the Week 3 dummy clips. Face (29 values, Person 2's layout): small noise, 10% of frames
    without a face (NaN + face_mask False), and for half of the clips a raised inner brow
    (column 0, blendshape_browInnerUp) during the signing, like a yes/no question marker.
    Those clips get " 질문" at the end of the sentence. The glosses are not changed.
    -> a hands-only model can only guess the marker (~50%); a working fusion model gets it right.
    Face NPZs go to <out_dir>/face/<id>.npz. The hand NPZs also get Person 1's repaired keys
    (hand_model_input, frame_indices, ...) so version 2 (Person 2's alignment) can read them."""
    out_dir = Path(out_dir)
    make_dummy_split(out_dir, n, signers, seed)
    rng = np.random.default_rng(seed + 1)
    (out_dir / "face").mkdir()
    names = np.array([f"blendshape_{i}" for i in range(18)] + ["eyebrow_l", "eyebrow_r", "mouth_w", "mouth_o",
                     "mouth_ratio", "head_pitch", "head_yaw", "head_roll", "head_pitch_rate",
                     "head_yaw_rate", "head_roll_rate"])
    for s in SPLITS:
        rows = read_split(out_dir / f"{s}.jsonl")
        for r in rows:
            with np.load(r["npz"]) as z:
                hand = {k: z[k] for k in z.files}
            T = hand["hand_keypoints"].shape[0]
            if "hand_model_input" not in hand:             # Person 1's repaired layout (needed by version 2)
                hv = hand["hand_valid"]
                hand.update(video_id=np.asarray(r["id"]), frame_indices=np.arange(T), fps=np.float32(30.0),
                            timestamps_ms=np.arange(T) * 1000.0 / 30.0, frame_present=np.ones(T, bool),
                            hand_model_input=np.where(hv[..., None], hand["hand_keypoints"], 0).astype(np.float32),
                            hand_valid=hv, hand_imputed=np.zeros_like(hv), hand_input_available=hv)
                np.savez_compressed(r["npz"], **hand)
            question = bool(rng.integers(2))
            x = rng.uniform(0.0, 0.15, size=(T, 29)).astype(np.float32)
            if question:
                a, b = sorted(rng.integers(0, T, size=2))
                x[a:max(b, a + 4), 0] += 0.7
            face_mask = rng.random(T) > 0.1
            x[~face_mask] = np.nan
            np.savez_compressed(out_dir / "face" / f"{r['id']}.npz", video_id=np.asarray(r["id"]),
                                frame_indices=np.arange(T), timestamps_ms=np.floor(np.arange(T) * 1000 / 30),
                                X_face_normalized=x, feature_names=names,
                                face_mask=face_mask, head_rate_valid_mask=np.ones(T, bool),
                                face_frame_present=np.ones(T, bool))
            if question:
                r["text"] = r["text"] + " " + QUESTION
        (out_dir / f"{s}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                                            encoding="utf-8")
    return out_dir


def question_accuracy(run_dir, split="dev", face_masked=False):
    """Dummy only, after evaluate_run(greedy): share of clips where "질문 or not" matches the reference."""
    tag = f"{split}_beam1_lp1.0_ng0" + ("_noface" if face_masked else "")
    recs = json.loads((Path(run_dir) / f"{tag}_predictions.json").read_text(encoding="utf-8"))
    return sum(r["prediction"].endswith(QUESTION) == r["reference"].endswith(QUESTION) for r in recs) / len(recs)
