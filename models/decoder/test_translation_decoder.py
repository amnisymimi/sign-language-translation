"""Week 3 (#9) checks: the decoder tested on DUMMY encoder outputs (no NIKL data needed, CPU, < 2 min).

Run from the repo root:
    python models/decoder/test_translation_decoder.py          # prints PASS per check
    python -m pytest models/decoder/test_translation_decoder.py  # same checks with pytest

What each check proves
  tokenizer        round trip, special ids match Week 1, unseen characters -> <unk>
  masks            padding / causal masks have the right shape and True positions
  shapes           decoder and full model give (B, L, V) logits and (B, S, G) CTC logits
  memory padding   changing padded memory frames does not change any output
  causality        changing a later target token does not change earlier outputs
  loss padding     extra <pad> columns do not change the loss
  generation       outputs have valid ids, end with <eos> or hit max_len, no <pad>/<bos> inside
  beam = greedy    beam search with beam=1 gives exactly the greedy output
  n-gram blocking  no repeated n-gram when blocking is on
  overfit          the decoder memorises 8 sentences from 8 dummy "videos" (learning works end to end)
  hand encoder     real Week 2 HandEncoder -> decoder, and Week 4-style 128-d fused memory
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from models.decoder.translation_decoder import (  # noqa: E402
    BOS, EOS, PAD, UNK, CharTokenizer, SignTranslationModel, TranslationDecoder, _banned_by_ngram,
    beam_search, causal_mask, greedy_decode, lengths_to_padding_mask, shift_targets,
    translation_loss, validity_to_padding_mask)
from models.encoders.hand_encoder import HandEncoder  # noqa: E402

SENTENCES = ["안녕하세요", "감사합니다", "회원 가입 하시겠어요?", "지금부터 두 시간 안에 해결할게요",
             "네 고객님 어떤 문의 사항이 있으신가요", "취소 가능합니다", "1시 30분 괜찮으세요", "환영합니다"]


def small_decoder(vocab, memory_dim=32, dropout=0.0):
    return TranslationDecoder(vocab, memory_dim, d_model=64, layers=2, heads=4, ff_dim=128, dropout=dropout)


def dummy_batch(tok, sentences, memory_dim=32, seed=0):
    """Dummy encoder output: each sentence gets its own random 'video' pattern; lengths differ;
    padded frames are filled with large noise so that any leak through the mask is visible."""
    g = torch.Generator().manual_seed(seed)
    B = len(sentences)
    lens = torch.randint(5, 20, (B,), generator=g)
    S = int(lens.max())
    memory = torch.randn(B, S, memory_dim, generator=g) * 50          # garbage in the padding
    for i in range(B):
        pattern = torch.randn(1, memory_dim, generator=g)
        memory[i, :lens[i]] = pattern + 0.1 * torch.randn(int(lens[i]), memory_dim, generator=g)
    pad = lengths_to_padding_mask(lens, S)
    target = torch.nn.utils.rnn.pad_sequence([torch.tensor(tok.encode(s)) for s in sentences],
                                             batch_first=True, padding_value=PAD)
    return memory, pad, lens, target


# ------------------------------------------------------------------------------------------
def test_tokenizer():
    tok = CharTokenizer.fit(SENTENCES)
    assert tok.tokens[:4] == ["<pad>", "<bos>", "<eos>", "<unk>"] and (PAD, BOS, EOS, UNK) == (0, 1, 2, 3)
    for s in SENTENCES:
        ids = tok.encode(s)
        assert ids[0] == BOS and ids[-1] == EOS and len(ids) == len(s) + 2
        assert tok.decode(ids) == s
    assert tok.encode("밥", add_special=False) == [UNK]                 # unseen character
    assert tok.decode([BOS, tok.index["안"], EOS, tok.index["녕"]]) == "안"   # stops at <eos>
    assert tok.decode(tok.encode("  안녕　하세요 ")) == "안녕 하세요"     # whitespace normalised
    nfd = "가"                                                  # 가 written as jamo
    assert tok.encode(nfd, add_special=False) == tok.encode("가", add_special=False)


def test_masks():
    pad = lengths_to_padding_mask(torch.tensor([3, 1]), 4)
    assert pad.tolist() == [[False, False, False, True], [False, True, True, True]]
    assert causal_mask(3).tolist() == [[False, True, True], [False, False, True], [False, False, False]]
    valid = torch.tensor([[True, True, False], [False, False, False]])
    assert validity_to_padding_mask(valid).tolist() == [[False, False, True], [False, True, True]]


def test_shapes():
    tok = CharTokenizer.fit(SENTENCES)
    dec = small_decoder(len(tok)).eval()
    memory, pad, _, target = dummy_batch(tok, SENTENCES)
    tin, tout = shift_targets(target)
    logits = dec(memory, pad, tin)
    assert logits.shape == (len(SENTENCES), tin.shape[1], len(tok)), logits.shape
    assert torch.isfinite(logits).all()
    assert tout.shape == tin.shape


def test_memory_padding_is_ignored():
    tok = CharTokenizer.fit(SENTENCES)
    dec = small_decoder(len(tok)).eval()
    memory, pad, _, target = dummy_batch(tok, SENTENCES)
    tin, _ = shift_targets(target)
    a = dec(memory, pad, tin)
    noisy = memory.clone()
    noisy[pad] = torch.randn_like(noisy[pad]) * 100
    longer = torch.cat([noisy, torch.randn(len(SENTENCES), 7, memory.shape[-1])], 1)
    longer_pad = torch.cat([pad, torch.ones(len(SENTENCES), 7, dtype=torch.bool)], 1)
    torch.testing.assert_close(a, dec(longer, longer_pad, tin), atol=1e-4, rtol=1e-4)


def test_causality():
    tok = CharTokenizer.fit(SENTENCES)
    dec = small_decoder(len(tok)).eval()
    memory, pad, _, target = dummy_batch(tok, SENTENCES)
    tin, _ = shift_targets(target)
    a = dec(memory, pad, tin)
    changed = tin.clone()
    changed[:, -1] = UNK
    b = dec(memory, pad, changed)
    torch.testing.assert_close(a[:, :-1], b[:, :-1], atol=1e-5, rtol=1e-5)
    assert not torch.allclose(a[:, -1], b[:, -1])           # the last position does see its own input


def test_loss_ignores_padding():
    tok = CharTokenizer.fit(SENTENCES)
    dec = small_decoder(len(tok)).eval()
    memory, pad, _, target = dummy_batch(tok, SENTENCES)
    tin, tout = shift_targets(target)
    loss = translation_loss(dec(memory, pad, tin), tout)
    extra = torch.cat([target, torch.zeros(len(SENTENCES), 5, dtype=torch.long)], 1)
    tin2, tout2 = shift_targets(extra)
    torch.testing.assert_close(loss, translation_loss(dec(memory, pad, tin2), tout2), atol=1e-5, rtol=1e-5)
    s, n = translation_loss(dec(memory, pad, tin), tout, reduction="sum")
    assert n == sum(len(x) + 1 for x in SENTENCES)          # characters + <eos>, no <pad>
    torch.testing.assert_close(s / n, loss, atol=1e-5, rtol=1e-5)
    ls = translation_loss(dec(memory, pad, tin), tout, label_smoothing=0.1)
    assert torch.isfinite(ls)


def test_generation_outputs():
    tok = CharTokenizer.fit(SENTENCES)
    dec = small_decoder(len(tok)).eval()
    memory, pad, _, _ = dummy_batch(tok, SENTENCES)
    tokens, finished = greedy_decode(dec, memory, pad, max_len=12)
    assert tokens.shape[0] == len(SENTENCES) and tokens.shape[1] <= 12
    for row, fin in zip(tokens.tolist(), finished.tolist()):
        body = row[:row.index(EOS)] if EOS in row else row
        assert fin == (EOS in row)
        assert all(4 <= t < len(tok) or t == UNK for t in body), body       # no <pad>/<bos> inside
        if fin:
            assert all(t == PAD for t in row[row.index(EOS) + 1:])
    for seq in beam_search(dec, memory, pad, beam=3, max_len=12):
        assert len(seq) <= 12 and BOS not in seq and PAD not in seq
        assert EOS not in seq[:-1]


def test_beam1_equals_greedy():
    tok = CharTokenizer.fit(SENTENCES)
    dec = small_decoder(len(tok)).eval()
    memory, pad, _, _ = dummy_batch(tok, SENTENCES, seed=3)
    g, _ = greedy_decode(dec, memory, pad, max_len=15)
    greedy = [[t for t in row if t != PAD] for row in g.tolist()]
    assert beam_search(dec, memory, pad, beam=1, max_len=15) == greedy


def test_ngram_blocking():
    assert sorted(_banned_by_ngram([5, 6, 7, 5, 6], 3)) == [7]
    assert _banned_by_ngram([5, 6], 3) == []
    tok = CharTokenizer.fit(SENTENCES)
    dec = small_decoder(len(tok)).eval()
    memory, pad, _, _ = dummy_batch(tok, SENTENCES)
    for n in (2, 3):
        tokens, _ = greedy_decode(dec, memory, pad, max_len=30, no_repeat_ngram=n)
        for row in tokens.tolist():
            row = [t for t in row if t not in (PAD, EOS)]
            grams = [tuple(row[i:i + n]) for i in range(len(row) - n + 1)]
            assert len(grams) == len(set(grams)), row


def test_overfit_dummy():
    """8 dummy videos -> 8 sentences. If masks, shifting or loss were wrong this would not reach 100%."""
    torch.manual_seed(0)
    tok = CharTokenizer.fit(SENTENCES)
    dec = small_decoder(len(tok), dropout=0.1)
    memory, pad, _, target = dummy_batch(tok, SENTENCES)
    tin, tout = shift_targets(target)
    opt = torch.optim.AdamW(dec.parameters(), lr=3e-3)
    extra = None                     # once greedy is right, train 150 more steps so the model is confident
    for step in range(600):
        dec.train()
        loss = translation_loss(dec(memory, pad, tin), tout, label_smoothing=0.1)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if extra is None and step % 50 == 49:
            dec.eval()
            g, _ = greedy_decode(dec, memory, pad, max_len=40)
            if [tok.decode(r) for r in g.tolist()] == SENTENCES:
                extra = 150
        elif extra is not None:
            extra -= 1
            if extra == 0:
                break
    dec.eval()
    g, _ = greedy_decode(dec, memory, pad, max_len=40)
    greedy = [tok.decode(r) for r in g.tolist()]
    beam = [tok.decode(r) for r in beam_search(dec, memory, pad, beam=4, max_len=40)]
    assert greedy == SENTENCES, list(zip(greedy, SENTENCES))
    assert beam == SENTENCES, list(zip(beam, SENTENCES))
    print(f"    memorised all {len(SENTENCES)} sentences after {step + 1} steps (loss {loss.item():.3f})")


def test_full_model_with_hand_encoder():
    """Real Week 2 HandEncoder on random (B, T, 170) features -> decoder + CTC head."""
    tok = CharTokenizer.fit(SENTENCES)
    enc = HandEncoder(170, hidden=64, lstm_layers=2, dropout=0.0)
    model = SignTranslationModel(enc, 64, len(tok), gloss_vocab_size=20,
                                 d_model=64, layers=2, heads=4, ff_dim=128, dropout=0.0).eval()
    B = 4
    x_lens = torch.tensor([37, 20, 9, 50])
    x = torch.randn(B, 50, 170)
    target = torch.nn.utils.rnn.pad_sequence([torch.tensor(tok.encode(s)) for s in SENTENCES[:B]],
                                             batch_first=True, padding_value=PAD)
    tin, tout = shift_targets(target)
    out = model(x, x_lens, tin)
    S = out["ctc_logits"].shape[1]
    assert S == (50 + 3) // 4, S                                       # 4x shorter (ceil)
    assert out["memory_lens"].tolist() == [10, 5, 3, 13]                # ceil(len / 4)
    assert out["logits"].shape == (B, tin.shape[1], len(tok))
    assert out["ctc_logits"].shape == (B, S, 20)
    gloss = torch.tensor([[3, 4, 5], [6, 7, 0], [8, 0, 0], [9, 10, 11]])
    ctc = model.ctc_loss(out["ctc_logits"], out["memory_lens"], gloss, torch.tensor([3, 2, 1, 3]))
    total = translation_loss(out["logits"], tout) + 1.0 * ctc
    assert torch.isfinite(total)
    total.backward()
    assert all(p.grad is not None for p in model.decoder.parameters() if p.requires_grad)
    assert model.encoder.frame_embed[0].weight.grad is not None          # gradients reach the encoder
    assert len(model.generate(x, x_lens, beam=1, max_len=10)) == B
    assert len(model.generate(x, x_lens, beam=3, max_len=10)) == B


def test_fusion_style_memory():
    """Week 4 (Person 2) fused features: (B, T, 128) with a validity mask (True = valid)."""
    tok = CharTokenizer.fit(SENTENCES)
    dec = TranslationDecoder(len(tok), memory_dim=128, d_model=64, layers=1, heads=4, ff_dim=128).eval()
    fused = torch.randn(3, 25, 128)
    valid = torch.ones(3, 25, dtype=torch.bool)
    valid[1, 18:] = False
    tokens, _ = greedy_decode(dec, fused, validity_to_padding_mask(valid), max_len=8)
    assert tokens.shape[0] == 3


def test_frame_traj_init_from_ctc():
    """norm="frame_traj" (176 inputs) started from a 170-input CTC checkpoint: old weights copied,
    the 6 new input columns start at 0, so the widened encoder gives exactly the old outputs."""
    import tempfile
    import numpy as np
    from features.manual.hand_features import feature_dim, hand_features
    from training.train_translation import Config, build_model, init_from_ctc, GlossVocab

    assert feature_dim(True, "frame") == 170 and feature_dim(True, "frame_traj") == 176
    coords = np.random.default_rng(0).uniform(300, 900, (30, 2, 21, 3)).astype(np.float32)
    coords[..., 2] = 1
    f170, f176 = hand_features(coords, norm="frame"), hand_features(coords, norm="frame_traj")
    assert f176.shape == (30, 176) and np.array_equal(f176[:, :170], f170)

    old = HandEncoder(170, hidden=64, lstm_layers=2, dropout=0.0)
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "best.pt"
        torch.save({"model": {f"encoder.{k}": v for k, v in old.state_dict().items()}, "epoch": 1}, path)
        cfg = Config(hidden=64, d_model=64, decoder_layers=1, ff_dim=128, ctc_weight=0.0, norm="frame_traj")
        gv = GlossVocab(["<blank>", "<unk>", "a"])
        model = build_model(cfg, 10, len(gv))
        init_from_ctc(model, str(path), gv)
    w = model.encoder.frame_embed[0].weight
    assert w.shape == (64, 176) and torch.equal(w[:, :170], old.frame_embed[0].weight) and not w[:, 170:].any()
    old.eval(); model.eval()
    x, lens = torch.from_numpy(f176)[None], torch.tensor([30])
    torch.testing.assert_close(model.encoder(x, lens)[0], old(x[..., :170], lens)[0])


ALL = [test_tokenizer, test_masks, test_shapes, test_memory_padding_is_ignored, test_causality,
       test_loss_ignores_padding, test_generation_outputs, test_beam1_equals_greedy, test_ngram_blocking,
       test_overfit_dummy, test_full_model_with_hand_encoder, test_fusion_style_memory,
       test_frame_traj_init_from_ctc]

if __name__ == "__main__":
    torch.manual_seed(0)
    failed = 0
    for t in ALL:
        try:
            t()
            print(f"PASS  {t.__name__}")
        except Exception as e:          # report every check, then exit non-zero
            failed += 1
            print(f"FAIL  {t.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(ALL) - failed}/{len(ALL)} checks passed")
    sys.exit(1 if failed else 0)
