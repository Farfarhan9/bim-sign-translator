"""MediaPipe (Tasks API) landmark extraction from a video file or frames.

Uses HandLandmarker (2 hands) + PoseLandmarker (lite). The Tasks API is used
instead of the old `mp.solutions.holistic` because the legacy solutions are
deprecated/removed in recent MediaPipe releases.
"""
import os
import urllib.request

import cv2
import numpy as np

from .featuresets import aspect_factor
from .config import (HAND_MODEL_URL, POSE_MODEL_URL, MAX_FRAMES, FRAME_WIDTH,
                     FEATURE_DIM, POSE_POINTS, POSE_DIM, HAND_DIM)

DEFAULT_MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "mediapipe_models")


def ensure_models(model_dir: str = DEFAULT_MODEL_DIR):
    """Download the two .task files once (about 13 MB total)."""
    os.makedirs(model_dir, exist_ok=True)
    paths = {}
    for name, url in (("hand", HAND_MODEL_URL), ("pose", POSE_MODEL_URL)):
        p = os.path.join(model_dir, os.path.basename(url.split("/latest/")[0]) + ".task")
        if not os.path.exists(p):
            print(f"Downloading {name} model -> {p}")
            urllib.request.urlretrieve(url, p)
        paths[name] = p
    return paths["hand"], paths["pose"]


def read_frames(path: str, max_frames: int = MAX_FRAMES, width: int = FRAME_WIDTH):
    """Return (list of RGB frames, fps). Frames are evenly sub-sampled to at
    most `max_frames` and resized to `width` px wide."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    if not frames:
        return [], fps

    if len(frames) > max_frames:
        idx = np.linspace(0, len(frames) - 1, max_frames).round().astype(int)
        step_fps = fps * max_frames / len(frames)
        frames = [frames[i] for i in idx]
        fps = step_fps

    out = []
    for f in frames:
        h, w = f.shape[:2]
        if w > width:
            f = cv2.resize(f, (width, int(h * width / w)), interpolation=cv2.INTER_AREA)
        out.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    return out, fps


class LandmarkExtractor:
    """Create ONCE and reuse (loading the models is the slow part).

    Not thread-safe: in Flask use one instance behind a lock.
    """

    def __init__(self, model_dir: str = DEFAULT_MODEL_DIR, aspect_correction: bool = True):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self._mp = mp
        # Rescale x/z so any frame shape (4:3 webcam, 9:16 phone) gives the same
        # numbers as the 16:9 training videos. No effect on 16:9 input.
        self.aspect_correction = aspect_correction
        hand_path, pose_path = ensure_models(model_dir)
        self.hands = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=hand_path),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=2,
                min_hand_detection_confidence=0.4,
                min_hand_presence_confidence=0.4,
                min_tracking_confidence=0.4))
        self.pose = vision.PoseLandmarker.create_from_options(
            vision.PoseLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=pose_path),
                running_mode=vision.RunningMode.VIDEO,
                num_poses=1))
        # VIDEO mode needs strictly increasing timestamps across ALL calls,
        # so we keep a running clock instead of restarting at 0 per video.
        self._ts = 0

    def _frame_features(self, rgb: np.ndarray, dt_ms: int) -> np.ndarray:
        self._ts += max(dt_ms, 1)
        img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB,
                             data=np.ascontiguousarray(rgb))
        feat = np.full(FEATURE_DIM, np.nan, np.float32)

        pr = self.pose.detect_for_video(img, self._ts)
        if pr.pose_landmarks:
            lm = pr.pose_landmarks[0][:POSE_POINTS]
            feat[:POSE_DIM] = np.array([[p.x, p.y, p.z] for p in lm], np.float32).ravel()

        hr = self.hands.detect_for_video(img, self._ts)
        used = set()
        for lms, hd in zip(hr.hand_landmarks, hr.handedness):
            arr = np.array([[p.x, p.y, p.z] for p in lms], np.float32).ravel()
            slot = 0 if hd[0].category_name == "Left" else 1
            if slot in used:            # both hands got the same label -> use other slot
                slot = 1 - slot
            if slot in used:
                continue
            used.add(slot)
            start = POSE_DIM + slot * HAND_DIM
            feat[start:start + HAND_DIM] = arr

        if self.aspect_correction:
            k = aspect_factor(rgb.shape[1], rgb.shape[0])
            feat[0::3] *= k        # x
            feat[2::3] *= k        # z (MediaPipe expresses z in x units)
        return feat

    def extract_frames(self, frames, fps: float = 30.0) -> np.ndarray:
        """frames: list of RGB uint8 arrays -> raw (n, 201) with NaN for missing."""
        dt = int(1000 / max(fps, 1))
        if not frames:
            return np.zeros((0, FEATURE_DIM), np.float32)
        self._ts += 1000            # gap between clips so trackers reset cleanly
        return np.stack([self._frame_features(f, dt) for f in frames])

    def extract_video(self, path: str) -> np.ndarray:
        frames, fps = read_frames(path)
        return self.extract_frames(frames, fps)

    def close(self):
        self.hands.close()
        self.pose.close()
