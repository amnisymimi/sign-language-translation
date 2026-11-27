"""Option B with 8 parts: dev and test from ALL parts, plus 1x / 2x / 4x / 8x training sets.

EDIT NEW_TRIMMED below: add the 4 new parts (names and folders) once they are extracted,
repaired and trimmed exactly like sp_7-9 (Person 1's pipeline + repair + trim_to_signing.py, margin 0.25).

Rules (same as the original sp_10 split, applied to all parts):
  - signer-independent: train J, JHJ, LSH, PHS, YJ | dev MK, MY | test SJ
  - conversation-independent: the same conversation ("slot") appears in every part; its ID number
    is 10 lower per part (sp_10 ...0950, sp_9 ...0940, ..., sp_4 ...0890, sp_3 ...0880). A slot
    belongs to the split its sp_10 clip is in. A new clip is kept only if its
    signer's split == its slot's split. So no conversation appears in two splits.
  - no Korean sentence appears in two splits (checked at the end)

dev and test are the SAME in every scale (all 8 parts); only train grows:
  x1 = sp_10 train | x2 = + sp_9 | x4 = + sp_7, sp_8, sp_9 | x8 = + all 7 other parts

Writes (never overwrites):
  DATASET/ctc_splits_b8_x1, _x2, _x4, _x8   (train/dev/test.jsonl)  -> CTC notebook
  DATASET/nikl_data_b8_x1,  _x2, _x4, _x8   (train/val/test.jsonl)  -> GRU notebook
(The 4-part folders *_big_* are left untouched.)

Usage (PowerShell):
    cd "D:\\project DL"
    python make_b8_splits.py
"""
import json
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

BASE = Path(r"D:\project DL\DATASET")
NEW_TRIMMED = {
    "sp_7": Path(r"D:\project DL\hand_trimmed\sp_7"),
    "sp_8": Path(r"D:\project DL\hand_trimmed\sp_8"),
    "sp_9": Path(r"D:\project DL\hand_trimmed\sp_9"),
    # the 4 new parts (sp_3 processed by a teammate: same pipeline + repair + trim, margin 0.25)
    "sp_3": Path(r"D:\project DL\hand_trimmed\sp_3"),
    "sp_4": Path(r"D:\project DL\hand_trimmed\sp_4"),
    "sp_5": Path(r"D:\project DL\hand_trimmed\sp_5"),
    "sp_6": Path(r"D:\project DL\hand_trimmed\sp_6"),
}
CTC_BASE = BASE / "ctc_splits_trimmed"   # existing sp_10 split, CTC format (train/dev/test)
GRU_BASE = BASE / "nikl_data_trimmed"    # existing sp_10 split, GRU format (train/val/test)
SIGNER_SPLIT = {"J": "train", "JHJ": "train", "LSH": "train", "PHS": "train", "YJ": "train",
                "MK": "dev", "MY": "dev", "SJ": "test"}
SCALES = {"x1": [], "x2": ["sp_9"], "x4": ["sp_7", "sp_8", "sp_9"],
          "x8": list(NEW_TRIMMED)}            # all 7 non-sp_10 parts
GRU_NAME = {"train": "train", "dev": "val", "test": "test"}


def nfc(s):
    return " ".join(unicodedata.normalize("NFC", str(s)).split())


def read_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def s(z, key):
    return str(np.asarray(z[key]).item()) if key in z.files else ""


# ---- existing sp_10 rows (kept exactly as they are) ----
old_ctc = {sp: read_jsonl(CTC_BASE / f"{sp}.jsonl") for sp in ("train", "dev", "test")}
old_gru = {sp: read_jsonl(GRU_BASE / f"{GRU_NAME[sp]}.jsonl") for sp in ("train", "dev", "test")}
for sp in old_ctc:
    if len(old_ctc[sp]) != len(old_gru[sp]):
        raise SystemExit(f"{sp}: CTC and GRU splits differ in size ({len(old_ctc[sp])} vs {len(old_gru[sp])})")

# Slot = the conversation a clip belongs to, named by its sp_10 clip ID.
# NIKL IDs are SXPAKOKS + a number; within one conversation the number is 10 lower per part:
#   sp_10 ...0950, sp_9 ...0940, ..., sp_5 ...0900, sp_4 ...0890, sp_3 ...0880.
# So "drop the last 2 digits" only works for sp_5-sp_10; the arithmetic below works for every part.
def slot_of(vid, part):
    k = int(part.split("_")[1])
    return vid[:8] + str(int(vid[8:]) + (10 - k) * 10)

slot_split, sp10_signer = {}, {}
for sp, rows in old_ctc.items():
    for r in rows:
        slot_split[r["id"]] = sp
        sp10_signer[r["id"]] = r["signer"]
for sp, rows in old_gru.items():
    for r in rows:
        if slot_split.setdefault(r["sample_id"], sp) != sp:
            raise SystemExit(f"slot {r['sample_id']} is in two splits in the existing data")

# ---- new parts ----
new = {part: {"train": [], "dev": [], "test": []} for part in NEW_TRIMMED}
report = {}
for part, folder in NEW_TRIMMED.items():
    if not folder.is_dir():
        raise SystemExit(f"missing trimmed folder: {folder}")
    c = Counter()
    for p in sorted(folder.glob("*.npz")):
        with np.load(p, allow_pickle=False) as z:
            vid, text, gloss, signer = s(z, "video_id") or p.stem, s(z, "korean_text"), s(z, "gloss").strip(), s(z, "signer_id")
            n_model = int(z["hand_model_input"].shape[0])
            n_raw = int(z["hand_keypoints"].shape[0]) if "hand_keypoints" in z.files else n_model
        slot = slot_of(vid, part)
        if sp10_signer.get(slot) == signer:
            c["same signer as sp_10 slot"] += 1
        split = SIGNER_SPLIT.get(signer)
        if split is None:
            c["unknown signer"] += 1
            continue
        if slot not in slot_split:
            c["slot not in sp_10"] += 1       # ID pattern differs: check before using this part
            continue
        if slot_split[slot] != split:
            c["conversation in another split"] += 1
            continue
        if not text or not gloss:
            c["empty text/gloss"] += 1
            continue
        ctc = {"id": vid, "npz": str(p.resolve()), "gloss": gloss, "text": text, "signer": signer, "frames": n_raw}
        gru = {"sample_id": vid, "signer_id": signer, "text": text, "gloss": gloss.split("/"),
               "num_frames": n_model, "fps": 30.0, "feature_path": str(p.resolve()),
               "feature_format": "person1", "source": part, "split": GRU_NAME[split]}
        new[part][split].append((ctc, gru))
        c[split] += 1
    report[part] = c
    print(f"{part}: train {c['train']}, dev {c['dev']}, test {c['test']} | dropped: "
          f"conversation in another split {c['conversation in another split']}, "
          f"unknown signer {c['unknown signer']}, empty {c['empty text/gloss']}, "
          f"slot not in sp_10 {c['slot not in sp_10']}")
    n_all = len(list(folder.glob("*.npz")))
    same = c["same signer as sp_10 slot"] / max(n_all, 1)
    print(f"      same signer as its sp_10 slot: {c['same signer as sp_10 slot']}/{n_all} ({100*same:.0f}%)")
    if c["slot not in sp_10"] > 0.5 * n_all or same < 0.7:
        raise SystemExit(f"{part}: IDs do not line up with sp_10 conversations (expected ~93% same signer). Stop and check.")

# ---- dev/test: all parts, same for every scale ----
held = {}
for sp in ("dev", "test"):
    ctc_rows = list(old_ctc[sp]) + [pr[0] for part in NEW_TRIMMED for pr in new[part][sp]]
    gru_rows = list(old_gru[sp]) + [pr[1] for part in NEW_TRIMMED for pr in new[part][sp]]
    held[sp] = (ctc_rows, gru_rows)

# ---- sentence check: no Korean sentence in two splits ----
texts = defaultdict(set)
all_train = list(old_ctc["train"]) + [pr[0] for part in NEW_TRIMMED for pr in new[part]["train"]]
for r in all_train:
    texts["train"].add(nfc(r["text"]))
for sp in ("dev", "test"):
    for r in held[sp][0]:
        texts[sp].add(nfc(r["text"]))
clash = {f"{a}-{b}": len(texts[a] & texts[b]) for a, b in (("train", "dev"), ("train", "test"), ("dev", "test"))}
print("shared sentences between splits:", clash)
if any(clash.values()):
    print("[WARN] some sentences are shared; they will be removed from TRAIN")
blocked = texts["dev"] | texts["test"]

# ---- write ----
for scale, parts in SCALES.items():
    extra = [pr for part in parts for pr in new[part]["train"]]
    extra = [pr for pr in extra if nfc(pr[0]["text"]) not in blocked]
    train_ctc = [r for r in old_ctc["train"] if nfc(r["text"]) not in blocked] + [pr[0] for pr in extra]
    train_gru = [r for r in old_gru["train"] if nfc(r["text"]) not in blocked] + [pr[1] for pr in extra]
    for kind, base_name in (("ctc", "ctc_splits_b8"), ("gru", "nikl_data_b8")):
        out = BASE / f"{base_name}_{scale}"
        if out.exists():
            raise SystemExit(f"{out} exists; splits are never overwritten")
        out.mkdir()
        i = 0 if kind == "ctc" else 1
        write_jsonl(out / "train.jsonl", train_ctc if kind == "ctc" else train_gru)
        write_jsonl(out / ("dev.jsonl" if kind == "ctc" else "val.jsonl"), held["dev"][i])
        write_jsonl(out / "test.jsonl", held["test"][i])
        if kind == "gru":
            (out / "split_report.json").write_text(json.dumps({
                "scale": scale, "extra_parts": parts,
                "splits": {GRU_NAME[sp]: n for sp, n in (("train", len(train_gru)), ("dev", len(held["dev"][1])),
                                                         ("test", len(held["test"][1])))},
                "signers": SIGNER_SPLIT, "rule": "signer- and conversation-independent (slot = sp_10 ID of the conversation: ID number + (10 - part) * 10)",
            }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{scale}: train {len(train_ctc)} | dev {len(held['dev'][0])} | test {len(held['test'][0])}")
