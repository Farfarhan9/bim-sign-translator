"""Shared constants. The SAME values must be used for training (Colab) and
inference (Flask backend), otherwise the model will see different features."""

# ---- Video sampling --------------------------------------------------------
SEQ_LEN = 30          # every clip becomes exactly 30 time steps for the model
MAX_FRAMES = 60       # at most 60 frames are run through MediaPipe per clip (speed)
FRAME_WIDTH = 480     # frames are resized to this width before MediaPipe (speed)

# ---- Landmarks -------------------------------------------------------------
# MediaPipe Pose has 33 points. 0-24 = face reference points, shoulders, elbows,
# wrists, finger tips of pose, and hips. Legs (25-32) are useless for signing.
POSE_POINTS = 25
HAND_POINTS = 21
COORDS = 3            # x, y, z

POSE_DIM = POSE_POINTS * COORDS            # 75
HAND_DIM = HAND_POINTS * COORDS            # 63
FEATURE_DIM = POSE_DIM + 2 * HAND_DIM      # 201  -> [pose | left hand | right hand]

# Pose landmark indices used for normalisation
L_SHOULDER, R_SHOULDER = 11, 12

# ---- MediaPipe model files (Tasks API) ------------------------------------
HAND_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
                  "hand_landmarker/float16/latest/hand_landmarker.task")
POSE_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
                  "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task")

VIDEO_EXTS = (".mp4", ".mov", ".avi", ".mkv", ".webm", ".3gp")
