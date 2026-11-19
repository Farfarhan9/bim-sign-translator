"""STAGE 1 - Look inside the Kaggle dataset before doing anything else.

Usage:
    python scripts/inspect_dataset.py --root /path/to/msl-medical

Writes:
    data/dataset_index.csv   path,label,frames,fps,seconds
    data/classes_all.txt     every class found
    data/classes.txt         SUGGESTED isolated (gloss) classes -> REVIEW IT!

A class is "suspected continuous" when its average clip is much longer than
the typical clip. Always open data/classes.txt and fix it by hand so it lists
exactly your 40 gloss (isolated) signs, one per line.
"""
import argparse
import csv
import os
import re
import sys
from collections import defaultdict

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bimcore.config import VIDEO_EXTS  # noqa: E402

def extract_sign_label(filename: str, fallback_folder: str) -> str:
    stem = os.path.splitext(filename)[0]
    parts = stem.split("_")
    # Match numeric IDs like 1..50 in tokens such as Albert_10_a or Sue_mum_10_a
    nums = [int(p) for p in parts if p.isdigit() and 1 <= int(p) <= 50]
    if nums:
        return str(nums[0])
    m = re.search(r"(?:^|_)(\d{1,2})(?:_|$)", stem)
    if m and 1 <= int(m.group(1)) <= 50:
        return str(int(m.group(1)))
    return fallback_folder

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="unzipped dataset folder")
    ap.add_argument("--out", default="data")
    ap.add_argument("--long-factor", type=float, default=1.8,
                    help="class avg duration > factor * median => continuous")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    rows = []
    for dirpath, _, files in os.walk(a.root):
        for f in sorted(files):
            if f.lower().endswith(VIDEO_EXTS):
                p = os.path.join(dirpath, f)
                label = extract_sign_label(f, os.path.basename(dirpath))         # label = parent folder
                cap = cv2.VideoCapture(p)
                n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                cap.release()
                rows.append(dict(path=os.path.relpath(p, a.root), label=label,
                                 frames=n, fps=round(fps, 2),
                                 seconds=round(n / fps, 2) if fps else 0, w=w, h=h))

    if not rows:
        print("No videos found. Check --root.")
        return

    with open(os.path.join(a.out, "dataset_index.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)

    by = defaultdict(list)
    for r in rows:
        by[r["label"]].append(r)
    med = float(np.median([r["seconds"] for r in rows]))

    print(f"\nFound {len(rows)} videos in {len(by)} classes. Median clip = {med:.2f}s")
    print(f"Resolutions: {sorted({(r['w'], r['h']) for r in rows})[:5]}")
    print(f"\n{'class':40s} {'videos':>6s} {'avg s':>7s}  note")
    gloss, cont = [], []
    for lab in sorted(by):
        vids = by[lab]
        avg = float(np.mean([v["seconds"] for v in vids]))
        is_cont = avg > a.long_factor * med
        (cont if is_cont else gloss).append(lab)
        print(f"{lab[:40]:40s} {len(vids):6d} {avg:7.2f}  {'<- continuous?' if is_cont else ''}")

    with open(os.path.join(a.out, "classes_all.txt"), "w") as fh:
        fh.write("\n".join(sorted(by)) + "\n")
    with open(os.path.join(a.out, "classes.txt"), "w") as fh:
        fh.write("\n".join(gloss) + "\n")
    print(f"\nSuggested gloss classes: {len(gloss)}  |  suspected continuous: {len(cont)}")
    print("=> Open data/classes.txt and make sure it contains exactly your 40 gloss signs.")
    counts = [len(v) for v in by.values()]
    print(f"Videos per class: min={min(counts)} max={max(counts)} mean={np.mean(counts):.1f}")
    if min(counts) < 10:
        print("WARNING: some classes have < 10 videos. Augmentation is essential; "
              "consider recording a few extra clips of those signs yourself.")


if __name__ == "__main__":
    main()
