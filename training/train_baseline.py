"""Train the Week 2 hand-only CTC baseline (run from the repo root).

    python -m training.train_baseline --train data/dummy/splits/train.jsonl \
        --dev data/dummy/splits/dev.jsonl --out runs/hand_dummy --epochs 30
"""
import argparse
import csv
import json
import os
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from evaluation.metrics import sentence_accuracy, wer
from models.encoders.hand_features import feature_dim
from models.hand_ctc_baseline import HandCTCModel
from training.dataset import HandGlossDataset, collate, read_split
from training.text import Vocab, ctc_greedy_decode


@torch.no_grad()
def evaluate(model, loader, vocab, device):
    model.eval()
    refs, hyps, ids, losses = [], [], [], []
    for b in loader:
        x, xl = b["x"].to(device), b["x_lens"].to(device)
        logits, lens = model(x, xl)
        loss = model.ctc_loss(logits, lens, b["y"].to(device), b["y_lens"].to(device))
        losses.append(loss.item())
        pred = logits.argmax(-1).cpu()
        for i in range(pred.shape[0]):
            hyps.append(vocab.decode(ctc_greedy_decode(pred[i, : lens[i]].tolist())))
            refs.append(vocab.decode(b["y"][i, : b["y_lens"][i]].tolist()))
        ids += b["ids"]
    return {"loss": float(np.mean(losses)), "wer": wer(refs, hyps),
            "sent_acc": sentence_accuracy(refs, hyps)}, list(zip(ids, refs, hyps))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--dev", required=True)
    ap.add_argument("--out", default="runs/hand_baseline")
    ap.add_argument("--target", default="gloss", choices=["gloss", "text"])
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--lstm_layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--max_frames", type=int, default=400)
    ap.add_argument("--no_velocity", action="store_true")
    ap.add_argument("--no_augment", action="store_true")
    ap.add_argument("--patience", type=int, default=10, help="early stop on dev WER")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(a.out, exist_ok=True)

    vocab = Vocab.build(r[a.target] for r in read_split(a.train))
    vocab.save(os.path.join(a.out, "vocab.json"))
    use_vel = not a.no_velocity
    train_ds = HandGlossDataset(a.train, vocab, a.target, a.max_frames, use_vel, train=not a.no_augment)
    dev_ds = HandGlossDataset(a.dev, vocab, a.target, a.max_frames, use_vel, train=False)
    train_dl = DataLoader(train_ds, a.batch_size, shuffle=True, collate_fn=collate, num_workers=a.workers)
    dev_dl = DataLoader(dev_ds, a.batch_size, shuffle=False, collate_fn=collate, num_workers=a.workers)

    model = HandCTCModel(feature_dim(use_vel), len(vocab), a.hidden, a.lstm_layers, a.dropout).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"device={device} vocab={len(vocab)} train={len(train_ds)} dev={len(dev_ds)} params={n_params/1e6:.2f}M")

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=3)
    cfg = vars(a) | {"vocab_size": len(vocab), "in_dim": feature_dim(use_vel), "params": n_params}
    with open(os.path.join(a.out, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    log_path = os.path.join(a.out, "log.csv")
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "dev_loss", "dev_wer", "dev_sent_acc", "lr", "sec"])

    best, bad = float("inf"), 0
    for ep in range(1, a.epochs + 1):
        model.train(); t0 = time.time(); tl = []
        for b in train_dl:
            logits, lens = model(b["x"].to(device), b["x_lens"].to(device))
            loss = model.ctc_loss(logits, lens, b["y"].to(device), b["y_lens"].to(device))
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step(); tl.append(loss.item())
        m, samples = evaluate(model, dev_dl, vocab, device)
        sched.step(m["wer"])
        lr = opt.param_groups[0]["lr"]
        row = [ep, np.mean(tl), m["loss"], m["wer"], m["sent_acc"], lr, time.time() - t0]
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([f"{v:.4f}" if isinstance(v, float) else v for v in row])
        print(f"ep {ep:3d} | train {row[1]:.3f} | dev loss {m['loss']:.3f} "
              f"WER {m['wer']:.2f}% sentAcc {m['sent_acc']:.1f}% | lr {lr:.1e}")
        print(f"   e.g. ref: {' '.join(samples[0][1])}\n        hyp: {' '.join(samples[0][2])}")

        if m["wer"] < best:
            best, bad = m["wer"], 0
            torch.save({"model": model.state_dict(), "config": cfg, "epoch": ep, "dev": m},
                       os.path.join(a.out, "best.pt"))
        else:
            bad += 1
            if bad >= a.patience:
                print(f"early stop at epoch {ep}")
                break
    print(f"best dev WER {best:.2f}%  -> {os.path.join(a.out, 'best.pt')}")


if __name__ == "__main__":
    main()
