"""Measure the frame-shape (aspect-ratio) problem on real test videos.

Each test clip (16:9) is centre-cropped to the shape of a laptop webcam (4:3)
and a portrait phone video (9:16). MediaPipe runs on every version, then the
model predicts:
    original 16:9            (reference)
    4:3  / 9:16 WITHOUT fix  (what the old code did on webcam / phone)
    4:3  / 9:16 WITH fix     (bimcore.featuresets.correct_aspect)

Usage (Colab):
    python scripts/aspect_check.py --root $DATA_ROOT --list $OUT/official_test.txt \
        --model-dir $MODELS/cnn_lstm_official --limit 80 --out $OUT/aspect_check.csv

Note: the crop also removes some background (and possibly elbows on very wide
signs), which is part of real phone use too. The WITH/WITHOUT difference on the
SAME crop isolates the frame-shape bug.
"""
import argparse
import csv
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bimcore.config import MAX_FRAMES, FRAME_WIDTH, VIDEO_EXTS  # noqa: E402
from bimcore.features import raw_to_model_input  # noqa: E402
from bimcore.featuresets import correct_aspect, derive  # noqa: E402
from bimcore.landmarks import LandmarkExtractor  # noqa: E402

ASPECTS = {"16:9": None, "4:3": 4 / 3, "9:16": 9 / 16}


def load_frames(path):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    if len(frames) > MAX_FRAMES:
        idx = np.linspace(0, len(frames) - 1, MAX_FRAMES).round().astype(int)
        fps = fps * MAX_FRAMES / len(frames)
        frames = [frames[i] for i in idx]
    return frames, fps


def crop_resize(frames, ratio):
    out = []
    for f in frames:
        h, w = f.shape[:2]
        if ratio is not None and w / h > ratio:            # crop the sides
            cw = int(round(h * ratio))
            x0 = (w - cw) // 2
            f = f[:, x0:x0 + cw]
        h, w = f.shape[:2]
        if w > FRAME_WIDTH:
            f = cv2.resize(f, (FRAME_WIDTH, int(h * FRAME_WIDTH / w)), interpolation=cv2.INTER_AREA)
        out.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="dataset root (searched recursively)")
    ap.add_argument("--list", required=True, help="e.g. official_test.txt (lines like 14/x.mp4)")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--limit", type=int, default=80, help="max clips (spread over classes)")
    ap.add_argument("--out", default="aspect_check.csv")
    a = ap.parse_args()

    from tensorflow import keras
    meta = json.load(open(os.path.join(a.model_dir, "labels.json")))
    classes, spec = meta["classes"], meta.get("feature_set", "base")
    model = keras.models.load_model(os.path.join(a.model_dir, "bim_model.keras"))

    files = {}
    for dp, _, fs in os.walk(a.root):
        for f in fs:
            if f.lower().endswith(VIDEO_EXTS):
                files[(os.path.basename(dp), f)] = os.path.join(dp, f)
    wanted = [l.strip().replace("\\", "/") for l in open(a.list) if l.strip()]
    items = []
    for w in wanted:
        lab, name = w.split("/")[-2], w.split("/")[-1]
        if (lab, name) in files and lab in classes:
            items.append((lab, files[(lab, name)]))
    # spread the limit evenly over classes
    items.sort(key=lambda t: (int(t[0]) if t[0].isdigit() else 0, t[1]))
    if a.limit and len(items) > a.limit:
        sel = np.linspace(0, len(items) - 1, a.limit).round().astype(int)
        items = [items[i] for i in sorted(set(sel))]
    print(f"{len(items)} clips")

    ext = LandmarkExtractor(aspect_correction=False)       # we apply the fix ourselves
    conds = ["16:9", "4:3 no-fix", "4:3 fix", "9:16 no-fix", "9:16 fix"]
    correct = {c: 0 for c in conds}
    rows = []
    for i, (lab, path) in enumerate(items):
        frames, fps = load_frames(path)
        row = dict(clip=os.path.basename(path), label=lab)
        for name, ratio in ASPECTS.items():
            fr = crop_resize(frames, ratio)
            raw = ext.extract_frames(fr, fps)
            h, w = fr[0].shape[:2]
            variants = {"16:9": raw} if ratio is None else {
                f"{name} no-fix": raw, f"{name} fix": correct_aspect(raw, w, h)}
            for cname, r in variants.items():
                p = model.predict(derive(raw_to_model_input(r), spec)[None], verbose=0)[0]
                pred = classes[int(p.argmax())]
                row[cname] = pred
                correct[cname] += int(pred == lab)
        rows.append(row)
        if (i + 1) % 10 == 0:
            print(f"  {i + 1}/{len(items)}  " + "  ".join(f"{c}={correct[c] / (i + 1):.2f}" for c in conds))
    ext.close()

    with open(a.out, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=["clip", "label"] + conds)
        wr.writeheader()
        wr.writerows(rows)
    print("\nACCURACY")
    for c in conds:
        print(f"  {c:12s} {correct[c] / max(len(items), 1):.3f}")
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
