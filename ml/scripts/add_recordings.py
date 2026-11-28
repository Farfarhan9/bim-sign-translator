"""Add your own recorded clips (from webcam_clip_test.py --collect) to the
training data.

    python scripts/add_recordings.py --rec-root my_recordings \
        --data data/landmarks.npz --out data/landmarks_plus.npz

Folder layout expected:  my_recordings/<class label>/*.mp4  (label = same names
as in classes.txt, e.g. "14"). The new samples get group = "self".
Then train on the new file:
    python scripts/train.py --data data/landmarks_plus.npz --arch cnn_lstm --out models/cnn_lstm_v2
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bimcore.config import VIDEO_EXTS  # noqa: E402
from bimcore.features import raw_to_model_input, hand_presence_ratio  # noqa: E402
from bimcore.landmarks import LandmarkExtractor  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rec-root", default="my_recordings")
    ap.add_argument("--data", default="data/landmarks.npz")
    ap.add_argument("--out", default="data/landmarks_plus.npz")
    ap.add_argument("--group", default="self")
    a = ap.parse_args()

    d = np.load(a.data)
    classes = [str(c) for c in d["classes"]]
    idx = {c: i for i, c in enumerate(classes)}
    groups = d["groups"] if "groups" in d.files else np.array(["all"] * len(d["y"]))

    ext = LandmarkExtractor()
    X, y, paths = [], [], []
    for lab in sorted(os.listdir(a.rec_root)):
        folder = os.path.join(a.rec_root, lab)
        if not os.path.isdir(folder):
            continue
        if lab not in idx:
            print(f"skip folder '{lab}' (not a model class)")
            continue
        for f in sorted(os.listdir(folder)):
            if not f.lower().endswith(VIDEO_EXTS):
                continue
            raw = ext.extract_video(os.path.join(folder, f))
            if hand_presence_ratio(raw) < 0.1:
                print("  no hands, skip", f)
                continue
            X.append(raw_to_model_input(raw))
            y.append(idx[lab])
            paths.append(f"{a.rec_root}/{lab}/{f}")
    ext.close()
    if not X:
        raise SystemExit("No usable recordings found.")

    np.savez_compressed(
        a.out,
        X=np.concatenate([d["X"], np.array(X, np.float32)]),
        y=np.concatenate([d["y"], np.array(y, np.int64)]),
        classes=d["classes"],
        paths=np.concatenate([d["paths"], np.array(paths)]),
        groups=np.concatenate([groups, np.array([a.group] * len(X))]))
    counts = np.bincount(y, minlength=len(classes))
    print(f"Added {len(X)} clips -> {a.out}")
    print("per class:", {classes[i]: int(c) for i, c in enumerate(counts) if c})


if __name__ == "__main__":
    main()