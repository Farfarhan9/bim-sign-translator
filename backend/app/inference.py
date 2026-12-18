"""Recognition engine: video file -> MediaPipe landmarks -> CNN-LSTM -> label.

Uses EXACTLY the same bimcore code as training (imported from ../ml), so the
features the model sees in production match the ones it was trained on.
"""
import json
import logging
import os
import threading
import time

import numpy as np

from bimcore.features import raw_to_model_input, hand_presence_ratio, mirror
from bimcore.featuresets import derive, correct_aspect

log = logging.getLogger(__name__)


class Predictor:
    def __init__(self, model_dir: str, threshold: float = 0.5):
        self.model_dir = model_dir
        self.threshold = threshold
        self.model = None
        self.meta = {}
        self.classes = []
        self.extractor = None
        self.error = None
        self._lock = threading.Lock()      # MediaPipe VIDEO mode is not thread-safe
        self.feature_set = "base"
        # TTA_MIRROR=1: average the prediction of the clip and its mirror image
        self.tta_mirror = os.getenv("TTA_MIRROR", "0") == "1"

    @property
    def ready(self):
        return self.model is not None and self.extractor is not None

    def load(self):
        mp = os.path.join(self.model_dir, "bim_model.keras")
        lp = os.path.join(self.model_dir, "labels.json")
        if not (os.path.exists(mp) and os.path.exists(lp)):
            self.error = f"Model files not found in {self.model_dir} (bim_model.keras, labels.json)"
            log.warning(self.error)
            return False
        try:
            from tensorflow import keras
            from bimcore.landmarks import LandmarkExtractor
            self.meta = json.load(open(lp))
            self.classes = self.meta["classes"]
            self.feature_set = self.meta.get("feature_set", "base")   # must match training
            self.model = keras.models.load_model(mp)
            self.extractor = LandmarkExtractor()
            # warm-up so the first real request is not slow
            self.model.predict(np.zeros((1,) + tuple(self.model.input_shape[1:]), np.float32),
                               verbose=0)
            log.info("Model loaded: %d classes", len(self.classes))
            return True
        except Exception as e:
            self.error = f"Failed to load model: {e}"
            log.exception(self.error)
            return False

    def _classify(self, raw: np.ndarray, t_start: float, t_lm: float) -> dict:
        ratio = hand_presence_ratio(raw)
        if ratio < 0.1:
            return dict(status="no_hands", label=None, confidence=0.0, top3=[],
                        landmark_ms=(t_lm - t_start) * 1000, model_ms=0.0)
        base = raw_to_model_input(raw)
        p = self.model(derive(base, self.feature_set)[None], training=False).numpy()[0]
        if self.tta_mirror:
            p = (p + self.model(derive(mirror(base), self.feature_set)[None],
                                training=False).numpy()[0]) / 2
        t_end = time.perf_counter()
        order = np.argsort(p)[::-1][:3]
        top3 = [dict(label=self.classes[i], confidence=float(p[i])) for i in order]
        best = top3[0]
        return dict(status="ok" if best["confidence"] >= self.threshold else "uncertain",
                    label=best["label"], confidence=best["confidence"], top3=top3,
                    landmark_ms=(t_lm - t_start) * 1000, model_ms=(t_end - t_lm) * 1000)

    def predict_video(self, path: str) -> dict:
        t0 = time.perf_counter()
        with self._lock:
            raw = self.extractor.extract_video(path)
        return self._classify(raw, t0, time.perf_counter())

    def predict_raw(self, raw_list, width=None, height=None) -> dict:
        """For a future on-device MediaPipe client that sends landmarks only.
        Send the camera frame width/height too, so the frame-shape fix is applied."""
        t0 = time.perf_counter()
        raw = np.array(raw_list, dtype=np.float32)
        if width and height:
            raw = correct_aspect(raw, int(width), int(height))
        return self._classify(raw, t0, time.perf_counter())
