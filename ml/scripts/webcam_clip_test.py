"""Clip-based webcam test + data collection (works like the mobile app's "Sign once").

Unlike webcam_demo.py (a sliding window that always contains half-finished
signs), this records ONE clip per key press, the same way the training videos
look: start from rest -> sign -> back to rest.

TEST mode (default):
    python scripts/webcam_clip_test.py --model-dir models/cnn_lstm
    SPACE = 3-2-1 countdown, record, predict (top-3 shown)   |   q = quit

COLLECT mode (record your own training clips for weak signs):
    python scripts/webcam_clip_test.py --model-dir models/cnn_lstm --collect 14
    every SPACE saves  my_recordings/14/<timestamp>.mp4  (and still shows the prediction)

Tips: sit ~1 m back so head, shoulders, elbows and both hands are visible;
light in front of you, not behind you.
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bimcore.config import FRAME_WIDTH, POSE_DIM, HAND_DIM  # noqa: E402
from bimcore.features import raw_to_model_input, hand_presence_ratio  # noqa: E402
from bimcore.featuresets import aspect_factor, derive  # noqa: E402
from bimcore.landmarks import LandmarkExtractor  # noqa: E402


def draw_points(img, row):
    """Draw detected landmarks so you can SEE what MediaPipe sees."""
    h, w = img.shape[:2]
    row = row.copy()
    row[0::3] /= aspect_factor(w, h)      # undo the frame-shape correction for drawing
    pts = row.reshape(-1, 3)
    n_pose = POSE_DIM // 3
    for i, (x, y, _) in enumerate(pts):
        if np.isnan(x):
            continue
        color = (255, 200, 0) if i < n_pose else ((0, 255, 0) if i < n_pose + HAND_DIM // 3 else (0, 128, 255))
        cv2.circle(img, (int(x * w), int(y * h)), 3, color, -1)


def put(img, text, y, color=(255, 255, 255), scale=0.8):
    cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4)
    cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="models/cnn_lstm")
    ap.add_argument("--seconds", type=float, default=3.0,
                    help="clip length; use roughly the average gloss duration from dataset_index.csv")
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--no-flip", action="store_true", help="don't mirror the preview")
    ap.add_argument("--collect", default=None, help="class label to save clips under")
    ap.add_argument("--rec-dir", default="my_recordings")
    a = ap.parse_args()

    from tensorflow import keras
    meta = json.load(open(os.path.join(a.model_dir, "labels.json")))
    classes = meta["classes"]
    model = keras.models.load_model(os.path.join(a.model_dir, "bim_model.keras"))
    ext = LandmarkExtractor()
    if a.collect and a.collect not in classes:
        print(f"WARNING: '{a.collect}' is not one of the model classes {classes[:5]}...")

    cap = cv2.VideoCapture(a.cam)
    state, t_state = "idle", 0.0
    frames, rows, result = [], [], []
    prev = time.time()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if not a.no_flip:
            frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        small = cv2.resize(frame, (FRAME_WIDTH, int(h * FRAME_WIDTH / w)))
        now = time.time()
        dt = int((now - prev) * 1000)
        prev = now
        row = ext._frame_features(cv2.cvtColor(small, cv2.COLOR_BGR2RGB), dt)
        view = frame.copy()
        draw_points(view, row)

        if state == "countdown":
            left = 3 - int(now - t_state)
            if left <= 0:
                state, t_state, frames, rows = "recording", now, [], []
            else:
                put(view, str(left), h // 2, (0, 255, 255), 3)
        if state == "recording":
            frames.append(frame)
            rows.append(row)
            put(view, f"REC {now - t_state:.1f}/{a.seconds:.1f}s", 30, (0, 0, 255))
            if now - t_state >= a.seconds:
                raw = np.stack(rows)
                ratio = hand_presence_ratio(raw)
                fps = len(frames) / max(now - t_state, 1e-3)
                if ratio < 0.1:
                    result = [("no hands detected", 0.0)]
                else:
                    p = model.predict(derive(raw_to_model_input(raw), meta.get("feature_set", "base"))[None],
                                      verbose=0)[0]
                    result = [(classes[i], float(p[i])) for i in np.argsort(p)[::-1][:3]]
                print(f"fps={fps:.1f} hands-in-frames={ratio:.0%} ->", result)
                if a.collect:
                    folder = os.path.join(a.rec_dir, a.collect)
                    os.makedirs(folder, exist_ok=True)
                    path = os.path.join(folder, f"{int(now)}.mp4")
                    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                    for f in frames:
                        vw.write(cv2.flip(f, 1) if not a.no_flip else f)  # save un-mirrored
                    vw.release()
                    print("saved", path)
                state = "idle"

        if state == "idle":
            put(view, "SPACE = record sign   q = quit" + (f"   [collect: {a.collect}]" if a.collect else ""),
                h - 15, scale=0.6)
            for k, (lab, c) in enumerate(result):
                put(view, f"{k + 1}. {lab}  {c:.2f}", 35 + 35 * k, (0, 255, 0) if k == 0 else (255, 255, 255))

        cv2.imshow("BIM clip test", view)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord(" ") and state == "idle":
            state, t_state = "countdown", now

    cap.release()
    cv2.destroyAllWindows()
    ext.close()


if __name__ == "__main__":
    main()
