"""Live demo on your LAPTOP webcam (test the model before the mobile app exists).

Keeps a sliding window of the last ~2.5 s of frames, predicts every 0.5 s and
shows the result when it is confident and stable. Press q to quit.

Usage:
    python scripts/webcam_demo.py --model-dir models
"""
import argparse
import collections
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bimcore.config import FRAME_WIDTH, POSE_DIM  # noqa: E402
from bimcore.features import raw_to_model_input  # noqa: E402
from bimcore.landmarks import LandmarkExtractor  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="models")
    ap.add_argument("--window", type=float, default=2.5, help="seconds")
    ap.add_argument("--threshold", type=float, default=0.6)
    ap.add_argument("--cam", type=int, default=0)
    a = ap.parse_args()

    from tensorflow import keras
    meta = json.load(open(os.path.join(a.model_dir, "labels.json")))
    model = keras.models.load_model(os.path.join(a.model_dir, "bim_model.keras"))
    ext = LandmarkExtractor()

    cap = cv2.VideoCapture(a.cam)
    buf = collections.deque()          # (time, feature-row)
    last_pred_t, shown, recent = 0.0, "", collections.deque(maxlen=3)
    prev = time.time()
    no_hand_frames = 0
    while True:
      ok, frame = cap.read()
      if not ok:
        break
      frame = cv2.flip(frame, 1)
      h, w = frame.shape[:2]
      small = cv2.resize(frame, (FRAME_WIDTH, int(h * FRAME_WIDTH / w)))
      now = time.time()
      dt = int((now - prev) * 1000)
      prev = now
      row = ext._frame_features(cv2.cvtColor(small, cv2.COLOR_BGR2RGB), dt)

      hands_now = not np.isnan(row[POSE_DIM:]).all()
      if not hands_now:
        no_hand_frames += 1
        # After ~0.3s without hands, clear stale window & prediction
        if no_hand_frames >= 6:
          buf.clear()
          recent.clear()
          shown = ""
      else:
        no_hand_frames = 0
        buf.append((now, row))
        while buf and now - buf[0][0] > a.window:
          buf.popleft()

      if hands_now and (now - last_pred_t > 0.5) and len(buf) >= 15:
        last_pred_t = now
        raw = np.stack([r for _, r in buf])
        p = model.predict(raw_to_model_input(raw)[None], verbose=0)[0]
        k = int(p.argmax())
        recent.append(k if p[k] >= a.threshold else -1)

        if len(recent) == recent.maxlen and len(set(recent)) == 1 and recent[0] >= 0:
          shown = f"{meta['classes'][k]} ({p[k]:.2f})"
        elif recent.count(-1) >= 2:
          shown = ""

      cv2.rectangle(frame, (0, 0), (w, 50), (0, 0, 0), -1)
      cv2.putText(
          frame, shown, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2
      )
      cv2.putText(
          frame,
          "hands" if hands_now else "no hands",
          (w - 150, 35),
          cv2.FONT_HERSHEY_SIMPLEX,
          0.7,
          (0, 200, 255),
          2,
      )
      cv2.imshow("BIM demo (q to quit)", frame)
      if cv2.waitKey(1) & 0xFF == ord("q"):
        break
    cap.release()
    cv2.destroyAllWindows()
    ext.close()


if __name__ == "__main__":
    main()
