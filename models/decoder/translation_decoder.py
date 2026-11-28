"""Week 3 (#9) — Translation decoder: encoded sign features -> Korean sentence.

The decoder is independent of the encoder. It accepts any ``memory`` tensor of shape
(B, S, memory_dim) plus a padding mask, so the same code works with

* Week 2's ``HandEncoder``  -> (B, T/4, 256) + lengths  (hands only, ``w3_hand_v1``)
* Week 4 fusion (Person 2)  -> (B, T, 128) + validity mask (hands + face, #12)

Contents
--------
CharTokenizer          Korean characters (NFC); same ids and file format as the Week 1 tokenizer
lengths_to_padding_mask, causal_mask, validity_to_padding_mask
TranslationDecoder     Transformer decoder (pre-LN) with cross-attention to the sign memory
translation_loss       token cross-entropy that ignores padding (optional label smoothing)
greedy_decode, beam_search   inference (beam: length penalty + optional n-gram blocking)
SignTranslationModel   encoder + (optional) CTC gloss head + decoder, trained jointly

Shapes use B = batch, S = memory length, L = target length, V = vocabulary size.
"""
from __future__ import annotations

import json
import math
import unicodedata
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

# --------------------------------------------------------------------------------------------
# 1. Tokenization and vocabulary
# --------------------------------------------------------------------------------------------
PAD, BOS, EOS, UNK = 0, 1, 2, 3
SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>", "<unk>"]


def normalize_text(text: str) -> str:
    """NFC + collapse whitespace. Same as Week 1, so references and scores stay comparable."""
    return " ".join(unicodedata.normalize("NFC", text).split())


class CharTokenizer:
    """One token per Korean character (syllable block), space and punctuation included.

    Why characters (big split, x4 train = 8,993 sentences, checked on val = 1,004):
      characters: 919 types, 0.11% of val tokens unseen, 2.7% of val sentences contain one
      words (eojeol): 12,384 types, 13.2% of val tokens unseen, 58.8% of val sentences contain one
      jamo: 93 types, but sequences twice as long (mean 58 vs 28 tokens)
    Vocabulary is fitted on TRAIN sentences only (no leakage).
    Ids: 0 <pad>, 1 <bos>, 2 <eos>, 3 <unk> — identical to the Week 1 ``Tokenizer``, so a saved
    ``tokenizer.json`` from either notebook can be loaded by the other.
    """

    def __init__(self, tokens):
        tokens = list(tokens)
        if tokens[:4] != SPECIAL_TOKENS or len(tokens) != len(set(tokens)):
            raise ValueError("vocabulary must start with <pad>, <bos>, <eos>, <unk> and have no duplicates")
        self.tokens = tokens
        self.index = {t: i for i, t in enumerate(tokens)}
        self.pad, self.bos, self.eos, self.unk = PAD, BOS, EOS, UNK

    def __len__(self):
        return len(self.tokens)

    @classmethod
    def fit(cls, texts):
        chars = sorted({c for t in texts for c in normalize_text(t)})
        return cls(SPECIAL_TOKENS + [c for c in chars if c not in SPECIAL_TOKENS])

    def encode(self, text, add_special=True):
        ids = [self.index.get(c, self.unk) for c in normalize_text(text)]
        return [self.bos] + ids + [self.eos] if add_special else ids

    def decode(self, ids):
        """Stops at the first <eos>; drops <pad>/<bos>; <unk> is kept as the literal '<unk>'."""
        out = []
        for i in ids:
            i = int(i)
            if i == self.eos:
                break
            if i in (self.pad, self.bos):
                continue
            out.append(self.tokens[i] if 0 <= i < len(self.tokens) else self.tokens[self.unk])
        return normalize_text("".join(out))

    def unk_rate(self, texts):
        ids = [i for t in texts for i in self.encode(t, add_special=False)]
        return sum(i == self.unk for i in ids) / max(len(ids), 1)

    def save(self, path):
        Path(path).write_text(json.dumps(self.tokens, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))


# --------------------------------------------------------------------------------------------
# 2. Masks.  PyTorch convention everywhere below: True = "ignore this position".
# --------------------------------------------------------------------------------------------
def lengths_to_padding_mask(lengths: torch.Tensor, max_len: int | None = None) -> torch.Tensor:
    """(B,) lengths -> (B, max_len) bool, True at padded positions."""
    max_len = int(lengths.max()) if max_len is None else max_len
    return torch.arange(max_len, device=lengths.device)[None, :] >= lengths[:, None]


def validity_to_padding_mask(valid: torch.Tensor) -> torch.Tensor:
    """Person 2's convention (True = valid frame) -> PyTorch padding mask (True = ignore).
    A sequence with no valid position would make attention undefined (softmax over nothing),
    so its first position is un-masked; check such clips upstream."""
    pad = ~valid.bool()
    empty = pad.all(dim=1)
    if bool(empty.any()):
        pad = pad.clone()
        pad[empty, 0] = False
    return pad


def causal_mask(length: int, device=None) -> torch.Tensor:
    """(L, L) bool, True above the diagonal: token t may only look at tokens <= t."""
    return torch.triu(torch.ones(length, length, dtype=torch.bool, device=device), diagonal=1)


# --------------------------------------------------------------------------------------------
# 3. Decoder
# --------------------------------------------------------------------------------------------
class PositionalEncoding(nn.Module):
    def __init__(self, dim, max_len=1024):
        super().__init__()
        pos = torch.arange(max_len).float()[:, None]
        div = torch.exp(torch.arange(0, dim, 2).float() * (-math.log(10000.0) / dim))
        pe = torch.zeros(max_len, dim)
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
        self.register_buffer("pe", pe[None], persistent=False)

    def forward(self, x):
        if x.shape[1] > self.pe.shape[1]:
            raise ValueError(f"sequence of length {x.shape[1]} is longer than the positional table")
        return x + self.pe[:, :x.shape[1]]


class TranslationDecoder(nn.Module):
    """Autoregressive Transformer decoder over characters.

    memory (B, S, memory_dim) --Linear+LayerNorm+position--> (B, S, d_model)
    target ids (B, L) --embedding+position--> N x [masked self-attention -> cross-attention
    to memory -> feed-forward] (pre-LayerNorm) --> logits (B, L, V)
    """

    def __init__(self, vocab_size, memory_dim, d_model=256, layers=3, heads=4, ff_dim=1024,
                 dropout=0.3, max_len=1024, tie_embeddings=True, memory_positions=True):
        super().__init__()
        if d_model % heads:
            raise ValueError("d_model must be divisible by heads")
        self.vocab_size, self.d_model = vocab_size, d_model
        self.memory_proj = nn.Sequential(nn.Linear(memory_dim, d_model), nn.LayerNorm(d_model))
        self.memory_positions = memory_positions
        self.position = PositionalEncoding(d_model, max_len)
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=PAD)
        self.dropout = nn.Dropout(dropout)
        layer = nn.TransformerDecoderLayer(d_model, heads, ff_dim, dropout, batch_first=True, norm_first=True)
        self.layers = nn.TransformerDecoder(layer, layers, norm=nn.LayerNorm(d_model))
        self.output = nn.Linear(d_model, vocab_size)
        nn.init.normal_(self.embedding.weight, 0.0, d_model ** -0.5)
        with torch.no_grad():
            self.embedding.weight[PAD].zero_()
        if tie_embeddings:
            self.output.weight = self.embedding.weight

    def prepare_memory(self, memory):
        """Project once; reused at every generation step."""
        m = self.memory_proj(memory)
        if self.memory_positions:
            m = self.position(m)
        return self.dropout(m)

    def decode(self, memory, memory_padding_mask, target_input):
        """memory already prepared. target_input (B, L) starts with <bos>. -> logits (B, L, V)."""
        L = target_input.shape[1]
        y = self.dropout(self.position(self.embedding(target_input) * math.sqrt(self.d_model)))
        y = self.layers(y, memory, tgt_mask=causal_mask(L, target_input.device),
                        tgt_key_padding_mask=target_input.eq(PAD),
                        memory_key_padding_mask=memory_padding_mask)
        return self.output(y)

    def forward(self, memory, memory_padding_mask, target_input):
        """memory (B, S, memory_dim), memory_padding_mask (B, S) True=pad, target_input (B, L)."""
        if memory.dim() != 3 or memory_padding_mask.shape != memory.shape[:2]:
            raise ValueError(f"memory {tuple(memory.shape)} and mask {tuple(memory_padding_mask.shape)} do not match")
        return self.decode(self.prepare_memory(memory), memory_padding_mask, target_input)


# --------------------------------------------------------------------------------------------
# 4. Loss
# --------------------------------------------------------------------------------------------
def shift_targets(target):
    """(B, L+1) [<bos> c1 ... cn <eos> <pad>...] -> input [<bos> ... cn], output [c1 ... <eos>] (teacher forcing)."""
    return target[:, :-1], target[:, 1:]


def translation_loss(logits, target_output, label_smoothing=0.0, reduction="mean"):
    """Cross-entropy per character, padding ignored. reduction='sum' returns (sum, n_tokens)."""
    flat_logits = logits.reshape(-1, logits.shape[-1]).float()
    flat_target = target_output.reshape(-1)
    if reduction == "sum":
        loss = F.cross_entropy(flat_logits, flat_target, ignore_index=PAD,
                               label_smoothing=label_smoothing, reduction="sum")
        return loss, int(target_output.ne(PAD).sum())
    return F.cross_entropy(flat_logits, flat_target, ignore_index=PAD, label_smoothing=label_smoothing)


# --------------------------------------------------------------------------------------------
# 5. Inference
# --------------------------------------------------------------------------------------------
def _banned_by_ngram(seq, n):
    """Tokens that would repeat an n-gram already in seq (seq excludes <bos>)."""
    if n <= 0 or len(seq) < n:
        return []
    prefix = tuple(seq[-(n - 1):]) if n > 1 else ()
    return [seq[i + n - 1] for i in range(len(seq) - n + 1) if tuple(seq[i:i + n - 1]) == prefix]


@torch.no_grad()
def greedy_decode(decoder, memory, memory_padding_mask, max_len=100, no_repeat_ngram=0):
    """-> tokens (B, <=max_len) ending in <eos> or cut at max_len (then padded with <pad>), finished (B,) bool."""
    mem = decoder.prepare_memory(memory)
    B, device = memory.shape[0], memory.device
    ys = torch.full((B, 1), BOS, dtype=torch.long, device=device)
    finished = torch.zeros(B, dtype=torch.bool, device=device)
    for _ in range(max_len):
        logits = decoder.decode(mem, memory_padding_mask, ys)[:, -1].float()
        logits[:, PAD] = -math.inf
        logits[:, BOS] = -math.inf
        if no_repeat_ngram:
            for b in range(B):
                banned = _banned_by_ngram(ys[b, 1:].tolist(), no_repeat_ngram)
                if banned:
                    logits[b, banned] = -math.inf
        nxt = logits.argmax(-1)
        nxt = torch.where(finished, torch.full_like(nxt, PAD), nxt)
        ys = torch.cat([ys, nxt[:, None]], dim=1)
        finished |= nxt.eq(EOS)
        if bool(finished.all()):
            break
    return ys[:, 1:], finished


@torch.no_grad()
def beam_search(decoder, memory, memory_padding_mask, beam=5, max_len=100, length_penalty=1.0,
                no_repeat_ngram=0):
    """Batched beam search. Score = log P / ((5 + len) / 6) ** length_penalty (Wu et al., 2016).
    Returns a list of B token lists (each ending in <eos> unless max_len was reached)."""
    B, K, device = memory.shape[0], beam, memory.device
    mem = decoder.prepare_memory(memory).repeat_interleave(K, dim=0)          # (B*K, S, d)
    mpad = memory_padding_mask.repeat_interleave(K, dim=0)
    ys = torch.full((B * K, 1), BOS, dtype=torch.long, device=device)
    scores = torch.full((B, K), -math.inf, device=device)
    scores[:, 0] = 0.0                       # all beams start identical: keep only one alive
    finished = [[] for _ in range(B)]        # (normalised score, tokens)
    done = [False] * B

    def norm(score, length):
        return score / (((5.0 + length) / 6.0) ** length_penalty)

    for step in range(max_len):
        logp = F.log_softmax(decoder.decode(mem, mpad, ys)[:, -1].float(), dim=-1)   # (B*K, V)
        logp[:, PAD] = -math.inf
        logp[:, BOS] = -math.inf
        if no_repeat_ngram:
            for r in range(B * K):
                banned = _banned_by_ngram(ys[r, 1:].tolist(), no_repeat_ngram)
                if banned:
                    logp[r, banned] = -math.inf
        V = logp.shape[-1]
        cand = (scores.view(-1, 1) + logp).view(B, K * V)
        top_scores, top_idx = cand.topk(2 * K, dim=1)
        top_scores, top_idx = top_scores.tolist(), top_idx.tolist()
        new_rows, new_tokens, new_scores = [], [], []
        for b in range(B):
            kept = []
            if not done[b]:
                for rank, (s, idx) in enumerate(zip(top_scores[b], top_idx[b])):
                    if s == -math.inf:
                        break
                    k, tok = divmod(idx, V)
                    row = b * K + k
                    if tok == EOS:
                        # only an <eos> that ranks among the K best candidates ends a hypothesis;
                        # lower-ranked ones would fill `finished` with unlikely sentences
                        if rank < K:
                            finished[b].append((norm(s, step + 1), ys[row, 1:].tolist() + [EOS]))
                        continue
                    kept.append((row, tok, s))
                    if len(kept) == K:
                        break
                finished[b] = sorted(finished[b], key=lambda x: x[0], reverse=True)[:K]
                best_alive = max((s for _, _, s in kept), default=-math.inf)
                # stop when K sentences are finished AND none of the open beams scores better now
                if len(finished[b]) >= K and (best_alive == -math.inf
                                              or finished[b][0][0] >= norm(best_alive, step + 1)):
                    done[b] = True
            while len(kept) < K:                # dead slots: keep shape, score -inf
                kept.append((b * K, PAD, -math.inf))
            for row, tok, s in kept:
                new_rows.append(row); new_tokens.append(tok); new_scores.append(s)
        ys = torch.cat([ys[new_rows], torch.tensor(new_tokens, device=device)[:, None]], dim=1)
        scores = torch.tensor(new_scores, device=device).view(B, K)
        if all(done):
            break
    results = []
    for b in range(B):
        if not finished[b]:                     # hit max_len: fall back to the best open beam
            k = int(scores[b].argmax())
            finished[b].append((norm(float(scores[b, k]), max_len), ys[b * K + k, 1:].tolist()))
        results.append(max(finished[b], key=lambda x: x[0])[1])
    return results


# --------------------------------------------------------------------------------------------
# 6. Full model: encoder + CTC gloss head + translation decoder (joint training)
# --------------------------------------------------------------------------------------------
class SignTranslationModel(nn.Module):
    """encoder(x, x_lens) -> (memory (B, S, D), memory_lens (B,)).

    loss = CE(characters) + ctc_weight * CTC(glosses)   (Camgoz et al., 2020)
    With gloss_vocab_size=None (or ctc_weight=0) it is a plain encoder-decoder.
    """

    def __init__(self, encoder, encoder_dim, vocab_size, gloss_vocab_size=None, **decoder_kwargs):
        super().__init__()
        self.encoder = encoder
        self.ctc_head = nn.Linear(encoder_dim, gloss_vocab_size) if gloss_vocab_size else None
        self.decoder = TranslationDecoder(vocab_size, encoder_dim, **decoder_kwargs)

    def encode(self, x, x_lens):
        memory, lens = self.encoder(x, x_lens)
        return memory, lens, lengths_to_padding_mask(lens, memory.shape[1])

    def forward(self, x, x_lens, target_input):
        memory, lens, pad = self.encode(x, x_lens)
        out = {"logits": self.decoder(memory, pad, target_input), "memory_lens": lens}
        if self.ctc_head is not None:
            out["ctc_logits"] = self.ctc_head(memory)
        return out

    @staticmethod
    def ctc_loss(ctc_logits, lens, gloss, gloss_lens):
        log_probs = F.log_softmax(ctc_logits.float(), dim=-1).transpose(0, 1)    # (S, B, G)
        return F.ctc_loss(log_probs, gloss, lens, gloss_lens, blank=0, reduction="mean", zero_infinity=True)

    @torch.no_grad()
    def generate(self, x, x_lens, beam=1, max_len=100, length_penalty=1.0, no_repeat_ngram=0):
        """-> list of B token lists. beam=1 is greedy."""
        memory, _, pad = self.encode(x, x_lens)
        if beam == 1:
            tokens, _ = greedy_decode(self.decoder, memory, pad, max_len, no_repeat_ngram)
            return [t.tolist() for t in tokens.cpu()]
        return beam_search(self.decoder, memory, pad, beam, max_len, length_penalty, no_repeat_ngram)
