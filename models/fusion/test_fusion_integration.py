"""Week 4 (#12) checks: hand + face streams -> fusion -> translation decoder (dummy data, CPU, < 2 min).

Run from the repo root:
    python models/fusion/test_fusion_integration.py          # prints PASS per check
    python -m pytest models/fusion/test_fusion_integration.py

What each check proves
  face loader        NaN / missing face / invalid head rates -> 0 + flag 0; wrong length is an error
  same frames        augmentation picks the same frames for hands and face (same random draws as Week 3)
  aligned streams    hand and face encoders give the same number of steps and lengths; face mask pooled like them
  shapes             full model: (B, T, 200) -> memory (B, S, 256) -> logits (B, L, V); greedy and beam run
  masks and gate     no face -> gate exactly 1; padded steps are 0; a clip with no face at all gives no NaN
  face is used       changing the face changes the memory; with the face masked it changes nothing
  gradients          every part (hand enc, face enc, cross-attention, gate, decoder) gets a gradient
  concat fusion      the simple baseline has the same interface
  CTC init           ctc_b8_x8 weights go into the hand branch only, unchanged
  overfit            the full model memorises 8 sentences from 8 dummy clips (training works end to end)
  face-only word     a word that only the face shows is learned with the face, not without it
  face fixes         per-clip face normalisation (identity removed, movements kept), whole-clip face
                     dropout in training only, gate bias at the start
  version 2          Person 2's alignment + her module as written: inputs from real-layout NPZs, shapes
                     (straight to decoder / with encoder), gate, face used, gradients, face-only word
  early fusion       fusion on raw frames: shapes, gate (no face -> 1, no hand -> 0), face used,
                     gradients, face-only word, and a clear error if asked to start from ctc_b8_x8
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from features.manual.hand_features import augment, feature_dim  # noqa: E402
from features.nonmanual.face_features import FACE_INPUT_DIM, load_face  # noqa: E402
from models.decoder.translation_decoder import (  # noqa: E402
    PAD, CharTokenizer, SignTranslationModel, greedy_decode, lengths_to_padding_mask, shift_targets,
    translation_loss)
from models.encoders.hand_encoder import HandEncoder  # noqa: E402
from models.encoders.multimodal_encoder import MultimodalEncoder, downsample_valid  # noqa: E402

HAND = feature_dim(True, "frame")          # 170
SENTENCES = ["안녕하세요", "감사합니다", "회원 가입 하시겠어요?", "지금부터 두 시간 안에 해결할게요",
             "네 고객님 어떤 문의 사항이 있으신가요", "취소 가능합니다", "1시 30분 괜찮으세요", "환영합니다"]


FLAGS = (84, 86)                            # the 2 "hand usable" columns of the 170 hand features


def small_encoder(fusion="cross_attention", dropout=0.0, use_face=True, level="mid"):
    return MultimodalEncoder(HAND, hidden=32, face_hidden=16, lstm_layers=2, dropout=dropout, fusion=fusion,
                             fusion_dim=32, heads=4, fusion_dropout=dropout, use_face=use_face,
                             fusion_level=level, hand_flag_cols=FLAGS)


def small_model(vocab, **kw):
    """kw goes to small_encoder (fusion, dropout, use_face, level)."""
    return SignTranslationModel(small_encoder(**kw), 32, vocab, d_model=32, layers=2, heads=4, ff_dim=64,
                                dropout=kw.get("dropout", 0.0))


def dummy_x(lens, seed=0, face_missing=0.2):
    g = torch.Generator().manual_seed(seed)
    T = max(lens)
    x = torch.zeros(len(lens), T, HAND + FACE_INPUT_DIM)
    for b, n in enumerate(lens):
        x[b, :n, :HAND + FACE_INPUT_DIM - 1] = torch.randn(n, HAND + FACE_INPUT_DIM - 1, generator=g)
        flag = (torch.rand(n, generator=g) > face_missing).float()
        x[b, :n, HAND:-1] *= flag[:, None]
        x[b, :n, -1] = flag
        x[b, :n, FLAGS[0]:FLAGS[1]] = 1.0                           # hands usable on every real frame
    return x, torch.tensor(lens)


def targets(tok, sentences):
    return torch.nn.utils.rnn.pad_sequence([torch.tensor(tok.encode(s)) for s in sentences],
                                           batch_first=True, padding_value=PAD)


def test_face_loader():
    T = 6
    x = np.random.default_rng(0).random((T, 29)).astype(np.float32)
    x[2], x[4, 5] = np.nan, np.nan
    names = np.array([f"f{i}" for i in range(26)] + ["head_pitch_rate", "head_yaw_rate", "head_roll_rate"])
    face_mask, rate_ok, present = np.ones(T, bool), np.ones(T, bool), np.ones(T, bool)
    face_mask[2], rate_ok[0], present[5] = False, False, False
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "a.npz"
        np.savez(p, X_face_normalized=x, feature_names=names, face_mask=face_mask,
                 head_rate_valid_mask=rate_ok, face_frame_present=present)
        out = load_face(p, T)
        assert out.shape == (T, FACE_INPUT_DIM) and np.isfinite(out).all()
        assert out[:, -1].tolist() == [1, 1, 0, 1, 1, 0]
        assert not out[0, 26:29].any() and np.array_equal(out[1, 26:29], x[1, 26:29])   # rate gated on frame 0
        assert out[4, 5] == 0 and out[4, 6] == x[4, 6]
        assert not load_face(Path(d) / "missing.npz", 4).any()                       # no file -> hands only
        try:
            load_face(p, T + 1)
            raise AssertionError("length mismatch was not caught")
        except ValueError:
            pass


def test_same_frames_for_both_streams():
    coords = np.random.default_rng(1).uniform(0, 1, (50, 2, 21, 3)).astype(np.float32)
    valid = np.ones((50, 2, 21), bool)
    np.random.seed(7)
    c1, v1, r1, z1 = augment(coords, valid)
    np.random.seed(7)
    c2, v2, r2, z2, idx = augment(coords, valid, return_index=True)
    assert np.array_equal(c1, c2) and (r1, z1) == (r2, z2)          # Week 3 behaviour unchanged
    assert np.array_equal(coords[idx], c2)                          # face[idx] = the same frames


def test_aligned_streams():
    enc = small_encoder().eval()
    hand_only = HandEncoder(HAND, 32, 2, 0.0).eval()
    for lens in ([1, 2, 3], [4, 5, 9], [17, 33, 40], [101, 7, 64]):
        x, x_lens = dummy_x(lens)
        mem, out_lens = enc(x, x_lens)
        ref, ref_lens = hand_only(x[..., :HAND], x_lens)
        assert mem.shape[:2] == ref.shape[:2] and torch.equal(out_lens, ref_lens), (lens, mem.shape, ref.shape)
    v = torch.zeros(1, 10, dtype=torch.bool)
    v[0, 5] = True                                                  # frame 5 -> step 1 (frames 4-7)
    assert downsample_valid(v, 3).tolist() == [[False, True, False]]


def test_shapes():
    tok = CharTokenizer.fit(SENTENCES)
    model = small_model(len(tok)).eval()
    x, x_lens = dummy_x([37, 20, 9, 50])
    tin, tout = shift_targets(targets(tok, SENTENCES[:4]))
    out = model(x, x_lens, tin)
    assert out["memory_lens"].tolist() == [10, 5, 3, 13]
    assert out["logits"].shape == (4, tin.shape[1], len(tok))
    memory, lens, pad = model.encode(x, x_lens)
    assert memory.shape == (4, 13, 32) and pad.shape == (4, 13)
    assert len(model.generate(x, x_lens, beam=1, max_len=10)) == 4
    assert len(model.generate(x, x_lens, beam=3, max_len=10)) == 4


def test_masks_and_gate():
    enc = small_encoder().eval()
    x, x_lens = dummy_x([30, 12, 25])
    x[2, :, HAND:] = 0                                              # clip 2: no face at all
    with torch.no_grad():
        mem, lens = enc(x, x_lens)
    last = enc.last
    assert torch.isfinite(mem).all()
    pad = lengths_to_padding_mask(lens, mem.shape[1])
    assert not mem[pad].any()                                       # padded steps are 0
    no_face = last["seq_valid"] & ~last["face_valid"]
    assert no_face.any() and torch.equal(last["gate"][no_face], torch.ones_like(last["gate"][no_face]))
    assert not last["face_valid"][2].any()


def test_face_is_used():
    torch.manual_seed(0)
    x, x_lens = dummy_x([30, 22], face_missing=0.0)
    x2 = x.clone()
    x2[..., HAND:-1] = torch.randn_like(x2[..., HAND:-1]) * (x2[..., -1:] > 0)   # other face, same flags
    for level in ("mid", "early"):
        for use_face, should_change in ((True, True), (False, False)):
            torch.manual_seed(0)
            enc = small_encoder(use_face=use_face, level=level).eval()
            with torch.no_grad():
                a, _ = enc(x, x_lens)
                b, _ = enc(x2, x_lens)
            changed = not torch.allclose(a, b)
            assert changed == should_change, f"{level}, use_face={use_face}: memory changed={changed}"


def test_gradients_reach_every_part():
    tok = CharTokenizer.fit(SENTENCES)
    model = small_model(len(tok)).train()
    x, x_lens = dummy_x([30, 22, 15, 40])
    tin, tout = shift_targets(targets(tok, SENTENCES[:4]))
    translation_loss(model(x, x_lens, tin)["logits"], tout).backward()
    e = model.encoder
    parts = {"hand encoder": e.hand.frame_embed[0].weight, "face encoder": e.face.frame_embed[0].weight,
             "face LSTM": e.face.lstm.weight_ih_l0,
             "hand->face attention": e.fusion.cross_attention.manual_to_facial.in_proj_weight,
             "face->hand attention": e.fusion.cross_attention.facial_to_manual.in_proj_weight,
             "gate": e.fusion.fusion.gate[0].weight, "decoder": model.decoder.memory_proj[0].weight}
    for name, p in parts.items():
        assert p.grad is not None and p.grad.abs().sum() > 0, f"no gradient in {name}"


def test_concat_fusion():
    tok = CharTokenizer.fit(SENTENCES)
    model = small_model(len(tok), fusion="concat").eval()
    x, x_lens = dummy_x([30, 12])
    tin, _ = shift_targets(targets(tok, SENTENCES[:2]))
    out = model(x, x_lens, tin)
    assert out["logits"].shape == (2, tin.shape[1], len(tok)) and torch.isfinite(out["logits"]).all()
    assert model.encoder.last["gate"] is None


def test_init_from_ctc_into_hand_branch():
    from training.train_translation import Config, GlossVocab, build_model, init_from_ctc
    old = HandEncoder(HAND, hidden=32, lstm_layers=2, dropout=0.0)
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "best.pt"
        torch.save({"model": {f"encoder.{k}": v for k, v in old.state_dict().items()}, "epoch": 1}, path)
        cfg = Config(hidden=32, face_hidden=16, fusion_dim=32, d_model=32, decoder_layers=1, ff_dim=64,
                     ctc_weight=0.0, fusion="cross_attention")
        model = build_model(cfg, 10, 3)
        face_before = {k: v.clone() for k, v in model.encoder.face.state_dict().items()}
        init_from_ctc(model, str(path), GlossVocab(["<blank>", "<unk>", "a"]))
    for k, v in old.state_dict().items():
        assert torch.equal(model.encoder.hand.state_dict()[k], v), k
    for k, v in model.encoder.face.state_dict().items():
        assert torch.equal(face_before[k], v), f"face encoder changed: {k}"


def _decode(model, x, x_lens, tok):
    model.eval()
    with torch.no_grad():
        memory, _, pad = model.encode(x, x_lens)
        g, _ = greedy_decode(model.decoder, memory, pad, max_len=40)
    return [tok.decode(r) for r in g.tolist()]


def _train(model, x, x_lens, tok, sentences, max_steps, lr=3e-3):
    """Train on one batch; stop 100 steps after greedy output is right (so the model is confident)."""
    tin, tout = shift_targets(targets(tok, sentences))
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    stop_at = max_steps
    for step in range(max_steps):
        model.train()
        loss = translation_loss(model(x, x_lens, tin)["logits"], tout)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if stop_at == max_steps and step % 50 == 49 and _decode(model, x, x_lens, tok) == sentences:
            stop_at = step + 100
        if step >= stop_at:
            break
    return _decode(model, x, x_lens, tok), loss.item(), step + 1


def test_overfit_small_batch():
    torch.manual_seed(0)
    tok = CharTokenizer.fit(SENTENCES)
    model = small_model(len(tok))
    x, x_lens = dummy_x([30, 22, 15, 40, 33, 18, 27, 36], seed=3)
    out, loss, steps = _train(model, x, x_lens, tok, SENTENCES, max_steps=1000)
    assert out == SENTENCES, list(zip(out, SENTENCES))
    print(f"    memorised all {len(SENTENCES)} sentences after {steps} steps (loss {loss:.3f})")


def test_face_only_word():
    """Same hands, two sentences: the only difference is a raised brow (face column 0).
    Only a model that really uses the face can tell them apart."""
    torch.manual_seed(0)
    sents = ["학교 가다", "학교 가다 질문"] * 4
    tok = CharTokenizer.fit(sents)
    x, x_lens = dummy_x([24] * 8, seed=5, face_missing=0.0)
    x[1::2] = x[0::2]                                               # identical hands AND face ...
    x[1::2, 4:16, HAND] += 3.0                                      # ... except the brow on the question clips
    for level in ("mid", "early"):
        results = {}
        for use_face in (True, False):
            torch.manual_seed(0)
            model = small_model(len(tok), use_face=use_face, level=level)
            out, _, _ = _train(model, x, x_lens, tok, sents, max_steps=600)
            results[use_face] = sum(o == s for o, s in zip(out, sents))
        assert results[True] == 8, (level, results)
        assert results[False] <= 4, (level, results)                # without the face: can't do better than guessing
        print(f"    {level}: correct with face {results[True]}/8, face masked {results[False]}/8")


def test_early_fusion():
    tok = CharTokenizer.fit(SENTENCES)
    model = small_model(len(tok), level="early")
    x, x_lens = dummy_x([37, 20, 9, 50])
    x[0, 5:9, FLAGS[0]:FLAGS[1]] = 0.0                              # clip 0: no usable hand on frames 5-8
    x[0, 5:9, -1] = 1.0                                             # ... but the face is there
    tin, tout = shift_targets(targets(tok, SENTENCES[:4]))
    model.eval()
    out = model(x, x_lens, tin)
    assert out["memory_lens"].tolist() == [10, 5, 3, 13]            # same 4x shortening after fusion
    assert out["logits"].shape == (4, tin.shape[1], len(tok)) and torch.isfinite(out["logits"]).all()
    gate = model.encoder.last["gate"]
    assert gate.shape == (4, 50, 32)                                # frame level (T, not T/4)
    no_face = (x[..., -1] < 0.5) & (torch.arange(50)[None] < x_lens[:, None])
    no_face[0, 5:9] = False
    assert no_face.any() and torch.equal(gate[no_face], torch.ones_like(gate[no_face]))
    assert torch.equal(gate[0, 5:9], torch.zeros_like(gate[0, 5:9]))   # hand missing -> face only
    assert len(model.generate(x, x_lens, beam=3, max_len=10)) == 4
    model.train()
    translation_loss(model(x, x_lens, tin)["logits"], tout).backward()
    e = model.encoder
    for name, p in {"fusion projection": e.fusion.manual_proj[0].weight, "face projection": e.fusion.facial_proj[0].weight,
                    "gate": e.fusion.fusion.gate[0].weight, "encoder after fusion": e.post.frame_embed[0].weight,
                    "decoder": model.decoder.memory_proj[0].weight}.items():
        assert p.grad is not None and p.grad.abs().sum() > 0, f"no gradient in {name}"


def test_face_clip_norm():
    T = 8
    rng = np.random.default_rng(2)
    x = rng.random((T, 29)).astype(np.float32) + 5.0           # big constant "resting face" offset
    x[3] = np.nan                                               # one frame without face
    names = np.array([f"f{i}" for i in range(26)] + ["head_pitch_rate", "head_yaw_rate", "head_roll_rate"])
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "a.npz"
        np.savez(p, X_face_normalized=x, feature_names=names, face_mask=np.isfinite(x[:, 0]))
        raw, normed = load_face(p, T), load_face(p, T, norm="clip")
    ok = raw[:, -1] > 0
    assert np.array_equal(raw[:, -1], normed[:, -1]) and not normed[~ok].any()
    np.testing.assert_allclose(normed[ok, :26].mean(0), 0, atol=1e-5)          # offset removed
    np.testing.assert_allclose(normed[ok, :26] - normed[ok, :26][0], raw[ok, :26] - raw[ok, :26][0], atol=1e-5)  # movement kept
    np.testing.assert_array_equal(normed[:, 26:29], raw[:, 26:29])              # rates untouched


def test_face_dropout_and_gate_bias():
    from training.train_translation import Config, GlossVocab, SignTextDataset, build_model, make_dummy_face_split
    with tempfile.TemporaryDirectory() as d:
        split = make_dummy_face_split(Path(d) / "s", n=40)
        from training.train_translation import read_split
        rows = read_split(split / "train.jsonl")
        tok = CharTokenizer.fit(r["text"] for r in rows)
        cfg = Config(fusion="cross_attention", face_dir=str(split / "face"), face_dropout=1.0, augment=False)
        train_ds = SignTextDataset(rows, tok, None, cfg, train=True)
        dev_ds = SignTextDataset(rows, tok, None, cfg, train=False)
        assert not train_ds[0]["x"][:, HAND:].any()                 # training: face hidden
        assert dev_ds[0]["x"][:, -1].any()                           # evaluation: face always there
    model = build_model(Config(hidden=32, face_hidden=16, fusion_dim=32, d_model=32, decoder_layers=1, ff_dim=64,
                               ctc_weight=0.0, fusion="cross_attention", fusion_gate_bias=2.0), 10, 3)
    assert torch.all(model.encoder.fusion.fusion.gate[0].bias == 2.0)


# ---------------------------------------------------------------- version 2 (Person 2's pipeline)
from features.nonmanual.nuhaa_inputs import NUHAA_INPUT_DIM, nuhaa_clip  # noqa: E402
from models.encoders.nuhaa_encoder import NuhaaPipelineEncoder  # noqa: E402

M, F_, MV, FV = 126, 29, 155, 156                               # column layout of the 173 inputs


def nuhaa_x(lens, seed=0, face_missing=0.2):
    g = torch.Generator().manual_seed(seed)
    x = torch.zeros(len(lens), max(lens), NUHAA_INPUT_DIM)
    for b, n in enumerate(lens):
        x[b, :n, :M + F_] = torch.rand(n, M + F_, generator=g)
        face = (torch.rand(n, generator=g) > face_missing).float()
        x[b, :n, M:M + F_] *= face[:, None]
        x[b, :n, MV], x[b, :n, FV] = 1.0, face
        t = torch.arange(n).float()[:, None]
        x[b, :n, FV + 1:] = torch.sin(t / (10 ** torch.arange(16).float() / 4))   # any fixed encoding
    return x, torch.tensor(lens)


def nuhaa_model(vocab, post="none", use_face=True, dropout=0.0):
    enc = NuhaaPipelineEncoder(d_model=32, heads=4, dropout=dropout, post=post, hidden=32, lstm_layers=2,
                               encoder_dropout=dropout, use_face=use_face)
    return SignTranslationModel(enc, enc.out_dim, vocab, d_model=32, layers=2, heads=4, ff_dim=64, dropout=dropout)


def test_nuhaa_inputs():
    from features.nonmanual.temporal_alignment import sinusoidal_temporal_encoding
    T, rng = 12, np.random.default_rng(0)
    frames = np.arange(100, 100 + T)                              # trimmed clips keep original frame numbers
    kp = rng.uniform(0, 1, (T, 2, 21, 3)).astype(np.float32)
    kp[..., 0] *= 1920
    kp[..., 1] *= 1080
    av = rng.random((T, 2, 21)) > 0.2
    kp[~av] = 0
    x = rng.random((T, 29)).astype(np.float32)
    x[4], x[0, 26:] = np.nan, np.nan
    fm = np.ones(T, bool)
    fm[4] = False
    ts = np.floor(frames * 1000 / 30).astype(float)
    ts[4] = np.nan                                                 # as trim_face_to_hand writes a missing row
    rate = np.ones(T, bool)
    rate[0] = False
    names = np.array([f"f{i}" for i in range(26)] + ["head_pitch_rate", "head_yaw_rate", "head_roll_rate"])
    with tempfile.TemporaryDirectory() as d:
        h, f = Path(d) / "h.npz", Path(d) / "f.npz"
        np.savez(h, video_id=np.asarray("V"), frame_indices=frames, timestamps_ms=frames * 1000 / 30., fps=np.float32(30),
                 hand_model_input=kp, hand_valid=av, hand_imputed=np.zeros_like(av), hand_input_available=av,
                 frame_present=np.ones(T, bool))
        np.savez(f, video_id=np.asarray("V"), frame_indices=frames, timestamps_ms=ts, X_face_normalized=x, face_mask=fm,
                 head_rate_valid_mask=rate, feature_names=names)
        out, al = nuhaa_clip(h, f)
        no_face, _ = nuhaa_clip(h, Path(d) / "missing.npz")
    assert out.shape == (T, NUHAA_INPUT_DIM) and np.isfinite(out).all()
    np.testing.assert_allclose(out[:, :M].reshape(T, 2, 21, 3)[..., 0], kp[..., 0] / 1920, rtol=1e-6)
    assert out[:, FV].tolist() == fm.astype(float).tolist()
    assert not out[4, M:M + F_].any() and not out[0, M + 26:M + F_].any() and out[1, M + 26] == x[1, 26]
    np.testing.assert_allclose(out[:, FV + 1:], sinusoidal_temporal_encoding(frames, 16), atol=1e-6)
    assert not no_face[:, M:M + F_].any() and not no_face[:, FV].any() and no_face[:, MV].all()


def test_nuhaa_model():
    tok = CharTokenizer.fit(SENTENCES)
    x, x_lens = nuhaa_x([37, 20, 9, 50])
    tin, tout = shift_targets(targets(tok, SENTENCES[:4]))
    for post, steps in (("none", [37, 20, 9, 50]), ("encoder", [10, 5, 3, 13])):
        model = nuhaa_model(len(tok), post=post).eval()
        out = model(x, x_lens, tin)
        assert out["memory_lens"].tolist() == steps, (post, out["memory_lens"])
        assert out["logits"].shape == (4, tin.shape[1], len(tok)) and torch.isfinite(out["logits"]).all()
        gate, fv = model.encoder.last["gate"], model.encoder.last["face_valid"]
        no_face = model.encoder.last["seq_valid"] & ~fv
        assert gate.shape == (4, 50, 32) and torch.equal(gate[no_face], torch.ones_like(gate[no_face]))
        assert len(model.generate(x, x_lens, beam=3, max_len=10)) == 4
        model.train()
        translation_loss(model(x, x_lens, tin)["logits"], tout).backward()
        f = model.encoder.fusion
        for name, p in {"hand projection": f.projection.manual_projection.weight,
                        "face projection": f.projection.facial_projection.weight,
                        "temporal projection": f.temporal_projection.weight, "gate": f.fusion.gate[0].weight,
                        "decoder": model.decoder.memory_proj[0].weight}.items():
            assert p.grad is not None and p.grad.abs().sum() > 0, f"{post}: no gradient in {name}"
    x2 = x.clone()
    x2[..., M:M + F_] = torch.rand_like(x2[..., M:M + F_]) * x2[..., FV:FV + 1]
    for use_face, should_change in ((True, True), (False, False)):
        torch.manual_seed(0)
        enc = nuhaa_model(len(tok), use_face=use_face).encoder.eval()
        with torch.no_grad():
            changed = not torch.allclose(enc(x, x_lens)[0], enc(x2, x_lens)[0])
        assert changed == should_change, f"version 2, use_face={use_face}: memory changed={changed}"


def test_nuhaa_face_only_word():
    sents = ["학교 가다", "학교 가다 질문"] * 4
    tok = CharTokenizer.fit(sents)
    x, x_lens = nuhaa_x([24] * 8, seed=5, face_missing=0.0)
    x[1::2] = x[0::2]
    x[1::2, 4:16, M] += 3.0                                         # raised brow only on the question clips
    for post in ("none", "encoder"):
        results = {}
        for use_face in (True, False):
            torch.manual_seed(0)
            out, _, _ = _train(nuhaa_model(len(tok), post=post, use_face=use_face), x, x_lens, tok, sents, max_steps=600)
            results[use_face] = sum(o == s for o, s in zip(out, sents))
        assert results[True] == 8 and results[False] <= 4, (post, results)
        print(f"    version 2 ({post}): correct with face {results[True]}/8, face masked {results[False]}/8")


def test_nuhaa_dataset_and_config():
    from training.train_translation import (Config, SignTextDataset, build_model, init_from_ctc, GlossVocab,
                                            make_dummy_face_split, read_split)
    with tempfile.TemporaryDirectory() as d:
        split = make_dummy_face_split(Path(d) / "s", n=40)
        rows = read_split(split / "train.jsonl")
        tok = CharTokenizer.fit(r["text"] for r in rows)
        cfg = Config(fusion="cross_attention", fusion_level="nuhaa", face_dir=str(split / "face"))
        item = SignTextDataset(rows, tok, None, cfg, train=True)[0]
        assert item["x"].shape[1] == NUHAA_INPUT_DIM and torch.isfinite(item["x"]).all()
    small = dict(fusion_dim=32, hidden=32, d_model=32, decoder_layers=1, ff_dim=64, ctc_weight=0.0,
                 fusion="cross_attention", fusion_level="nuhaa")
    model = build_model(Config(**small), 10, 3)
    assert isinstance(model.encoder, NuhaaPipelineEncoder)
    for bad in (dict(fusion="concat"), dict(face_norm="clip"), dict(fusion_gate_bias=2.0)):
        try:
            build_model(Config(**{**small, **bad}), 10, 3)
            raise AssertionError(f"version 2 accepted {bad}")
        except ValueError:
            pass
    try:
        init_from_ctc(model, "unused.pt", GlossVocab(["<blank>", "<unk>", "a"]))
        raise AssertionError("version 2 accepted a CTC checkpoint")
    except ValueError:
        pass


def test_early_fusion_refuses_ctc_init():
    from training.train_translation import Config, GlossVocab, build_model, init_from_ctc
    cfg = Config(hidden=32, face_hidden=16, fusion_dim=32, d_model=32, decoder_layers=1, ff_dim=64,
                 ctc_weight=0.0, fusion="cross_attention", fusion_level="early")
    model = build_model(cfg, 10, 3)
    assert model.encoder.level == "early" and model.encoder.hand_flag_cols == FLAGS
    try:
        init_from_ctc(model, "unused.pt", GlossVocab(["<blank>", "<unk>", "a"]))
        raise AssertionError("early fusion accepted a CTC checkpoint")
    except ValueError:
        pass


ALL = [test_face_loader, test_same_frames_for_both_streams, test_aligned_streams, test_shapes,
       test_masks_and_gate, test_face_is_used, test_gradients_reach_every_part, test_concat_fusion,
       test_init_from_ctc_into_hand_branch, test_overfit_small_batch, test_face_only_word,
       test_early_fusion, test_early_fusion_refuses_ctc_init, test_face_clip_norm, test_face_dropout_and_gate_bias,
       test_nuhaa_inputs, test_nuhaa_model, test_nuhaa_face_only_word, test_nuhaa_dataset_and_config]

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
