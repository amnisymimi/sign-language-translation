"""Evaluate a hand-only baseline checkpoint; writes metrics + per-clip predictions next to it.

    python -m evaluation.evaluate_baseline --ckpt runs/hand_dummy/best.pt --split data/dummy/splits/test.jsonl
"""
import argparse
import json
import os

import torch
from torch.utils.data import DataLoader

from models.hand_ctc_baseline import HandCTCModel
from training.dataset import HandGlossDataset, collate
from training.text import Vocab
from training.train_baseline import evaluate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--batch_size", type=int, default=32)
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(a.ckpt, map_location=device)
    cfg = ck["config"]
    run_dir = os.path.dirname(os.path.abspath(a.ckpt))
    vocab = Vocab.load(os.path.join(run_dir, "vocab.json"))

    ds = HandGlossDataset(a.split, vocab, cfg["target"], cfg["max_frames"], not cfg["no_velocity"])
    dl = DataLoader(ds, a.batch_size, collate_fn=collate)
    model = HandCTCModel(cfg["in_dim"], cfg["vocab_size"], cfg["hidden"], cfg["lstm_layers"], cfg["dropout"])
    model.load_state_dict(ck["model"])
    model.to(device)

    m, samples = evaluate(model, dl, vocab, device)
    name = os.path.splitext(os.path.basename(a.split))[0]
    with open(os.path.join(run_dir, f"pred_{name}.tsv"), "w", encoding="utf-8") as f:
        f.write("id\tref\thyp\n")
        for sid, r, h in samples:
            f.write(f"{sid}\t{' '.join(r)}\t{' '.join(h)}\n")
    with open(os.path.join(run_dir, f"metrics_{name}.json"), "w") as f:
        json.dump(m | {"checkpoint_epoch": ck["epoch"], "n_clips": len(ds)}, f, indent=2)
    print(f"{name}: WER {m['wer']:.2f}%  sentence acc {m['sent_acc']:.1f}%  loss {m['loss']:.3f}  ({len(ds)} clips)")


if __name__ == "__main__":
    main()
