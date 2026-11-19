"""STAGE 2 - Run MediaPipe over every video once and cache the landmarks.

Usage (Colab or laptop):
    python scripts/extract_landmarks.py --root /path/to/msl-medical \
        --classes data/classes.txt --out data

Writes:
    data/raw/<label>/<video>.npy   raw landmarks per video (n_frames, 201), NaN = missing
    data/landmarks.npz             X (N, 30, 201), y (N,), classes, paths, groups

It is RESUMABLE: already-extracted videos are skipped, so if Colab disconnects
just run it again. Raw files let you change normalisation later without
re-running MediaPipe (the slow part).

--group-regex: if the file names contain a signer id (e.g. "S03_sakit_01.mp4")
pass a regex with one group, e.g. --group-regex "^(S\\d+)_". Then train.py
can keep each signer entirely in train OR test (a fairer, signer-independent
evaluation).
"""
import argparse
import csv
import os
import re
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bimcore.features import raw_to_model_input, hand_presence_ratio  # noqa: E402
from bimcore.landmarks import LandmarkExtractor  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--classes", default="data/classes.txt")
    ap.add_argument("--index", default="data/dataset_index.csv")
    ap.add_argument("--out", default="data")
    ap.add_argument("--group-regex", default=None)
    ap.add_argument("--min-hands", type=float, default=0.1,
                    help="skip clips where hands are visible in < 10%% of frames")
    a = ap.parse_args()

    classes = [c.strip() for c in open(a.classes) if c.strip()]
    cls_idx = {c: i for i, c in enumerate(classes)}
    with open(a.index) as fh:
        items = [r for r in csv.DictReader(fh) if r["label"] in cls_idx]
    print(f"{len(items)} videos across {len(classes)} classes")

    ext = LandmarkExtractor()
    raw_dir = os.path.join(a.out, "raw")
    X, y, paths, groups, skipped = [], [], [], [], []
    t0 = time.time()
    for i, r in enumerate(items):
        rel = r["path"]
        cache = os.path.join(raw_dir, r["label"], os.path.splitext(os.path.basename(rel))[0] + ".npy")
        if os.path.exists(cache):
            raw = np.load(cache)
        else:
            try:
                raw = ext.extract_video(os.path.join(a.root, rel))
            except Exception as e:                      # corrupt video etc.
                print("  !! failed", rel, e)
                skipped.append(rel)
                continue
            os.makedirs(os.path.dirname(cache), exist_ok=True)
            np.save(cache, raw)

        if hand_presence_ratio(raw) < a.min_hands:
            print("  !! no hands detected, skipping", rel)
            skipped.append(rel)
            continue

        X.append(raw_to_model_input(raw))
        y.append(cls_idx[r["label"]])
        paths.append(rel)
        g = "all"
        if a.group_regex:
            m = re.search(a.group_regex, os.path.basename(rel))
            g = m.group(1) if m else "unknown"
        groups.append(g)

        if (i + 1) % 25 == 0:
            el = time.time() - t0
            print(f"  {i + 1}/{len(items)}  ({el / (i + 1):.2f}s per video)")

    ext.close()
    np.savez_compressed(os.path.join(a.out, "landmarks.npz"),
                        X=np.array(X, np.float32), y=np.array(y, np.int64),
                        classes=np.array(classes), paths=np.array(paths),
                        groups=np.array(groups))
    print(f"\nSaved {len(X)} samples -> {a.out}/landmarks.npz ; skipped {len(skipped)}")


if __name__ == "__main__":
    main()
