"""Predict one video file from the command line (quick test on your laptop).

Usage:
    python scripts/predict_video.py --model-dir models path/to/clip.mp4
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bimcore.features import raw_to_model_input, hand_presence_ratio  # noqa: E402
from bimcore.featuresets import derive  # noqa: E402
from bimcore.landmarks import LandmarkExtractor  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--model-dir", default="models")
    a = ap.parse_args()

    from tensorflow import keras
    meta = json.load(open(os.path.join(a.model_dir, "labels.json")))
    model = keras.models.load_model(os.path.join(a.model_dir, "bim_model.keras"))
    ext = LandmarkExtractor()

    t0 = time.perf_counter()
    raw = ext.extract_video(a.video)
    t1 = time.perf_counter()
    if hand_presence_ratio(raw) < 0.1:
        print("No hands detected.")
        return
    p = model.predict(derive(raw_to_model_input(raw), meta.get("feature_set", "base"))[None],
                      verbose=0)[0]
    t2 = time.perf_counter()
    for i in np.argsort(p)[::-1][:5]:
        print(f"{meta['classes'][i]:30s} {p[i]:.3f}")
    print(f"\nlandmarks {1000 * (t1 - t0):.0f} ms | model {1000 * (t2 - t1):.0f} ms")


if __name__ == "__main__":
    main()
