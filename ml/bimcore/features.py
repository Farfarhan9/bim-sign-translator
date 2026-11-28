"""Pure-NumPy feature processing (no MediaPipe / TensorFlow needed).

Pipeline for one video:
    raw  (n_frames, 201)  NaN = landmark not detected
      -> interpolate_gaps()      fill short hand drop-outs (motion blur)
      -> normalize_sequence()    body-centred, shoulder-width scaled, NaN -> 0
      -> resample()              exactly SEQ_LEN frames
    = model input (SEQ_LEN, 201)
"""
import numpy as np

from .config import (SEQ_LEN, FEATURE_DIM, POSE_DIM, HAND_DIM, POSE_POINTS,
                     L_SHOULDER, R_SHOULDER, COORDS)

# left/right pairs inside pose points 0..24 (used for mirror augmentation)
POSE_LR_PAIRS = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14),
                 (15, 16), (17, 18), (19, 20), (21, 22), (23, 24)]

LH = slice(POSE_DIM, POSE_DIM + HAND_DIM)
RH = slice(POSE_DIM + HAND_DIM, FEATURE_DIM)


def interpolate_gaps(seq: np.ndarray, max_gap: int = 4) -> np.ndarray:
    """Linearly fill NaN gaps of <= max_gap frames, column by column."""
    seq = seq.copy()
    n = len(seq)
    if n < 3:
        return seq
    for block in (slice(0, POSE_DIM), LH, RH):
        present = ~np.isnan(seq[:, block]).any(axis=1)
        idx = np.where(present)[0]
        if len(idx) < 2:
            continue
        for a, b in zip(idx[:-1], idx[1:]):
            gap = b - a - 1
            if 0 < gap <= max_gap:
                for k in range(1, gap + 1):
                    t = k / (gap + 1)
                    seq[a + k, block] = (1 - t) * seq[a, block] + t * seq[b, block]
    return seq


def normalize_sequence(seq: np.ndarray) -> np.ndarray:
    """Make features independent of where the signer stands and how far away.

    Every (x, y, z) is shifted so the shoulder mid-point is the origin and
    divided by the shoulder width. Missing points become 0."""
    seq = seq.astype(np.float32).copy()
    n = len(seq)
    pts = seq.reshape(n, -1, COORDS)          # (n, 67, 3)

    last_c, last_s = np.array([0.5, 0.5, 0.0], np.float32), 0.3
    for i in range(n):
        ls, rs = pts[i, L_SHOULDER], pts[i, R_SHOULDER]
        if not (np.isnan(ls).any() or np.isnan(rs).any()):
            c = (ls + rs) / 2.0
            s = float(np.linalg.norm(ls[:2] - rs[:2]))
            if s > 1e-3:
                last_c, last_s = c, s
        pts[i] = (pts[i] - last_c) / last_s

    out = pts.reshape(n, FEATURE_DIM)
    out = np.nan_to_num(out, nan=0.0)
    return np.clip(out, -10, 10).astype(np.float32)


def resample(seq: np.ndarray, length: int = SEQ_LEN) -> np.ndarray:
    """Uniformly pick `length` frames (repeats frames if the clip is short)."""
    n = len(seq)
    if n == 0:
        return np.zeros((length, FEATURE_DIM), np.float32)
    idx = np.linspace(0, n - 1, length).round().astype(int)
    return seq[idx].astype(np.float32)


def trim_idle(seq: np.ndarray, pad: int = 2) -> np.ndarray:
    """Cut frames at start/end where NO hand is visible (signer not signing yet)."""
    hands = ~np.isnan(seq[:, POSE_DIM:]).all(axis=1)
    idx = np.where(hands)[0]
    if len(idx) == 0:
        return seq
    a, b = max(idx[0] - pad, 0), min(idx[-1] + pad + 1, len(seq))
    return seq[a:b]


def raw_to_model_input(raw: np.ndarray) -> np.ndarray:
    """raw (n, 201 with NaNs) -> (SEQ_LEN, 201) float32. Used in train AND serve."""
    raw = trim_idle(raw)
    raw = interpolate_gaps(raw)
    return resample(normalize_sequence(raw))


def hand_presence_ratio(raw: np.ndarray) -> float:
    """Fraction of frames with at least one hand. Used to reject empty clips."""
    if len(raw) == 0:
        return 0.0
    return float((~np.isnan(raw[:, POSE_DIM:]).all(axis=1)).mean())


# ---------------------------------------------------------------- augmentation
def mirror(x: np.ndarray) -> np.ndarray:
    """Flip horizontally: negate x, swap left/right hands and pose pairs.
    Makes the model work for left-handed signers and front/back cameras."""
    x = x.copy()
    n = len(x)
    pts = x.reshape(n, -1, COORDS)
    pts[..., 0] *= -1
    for a, b in POSE_LR_PAIRS:
        pts[:, [a, b]] = pts[:, [b, a]]
    lh = pts[:, POSE_POINTS:POSE_POINTS + 21].copy()
    pts[:, POSE_POINTS:POSE_POINTS + 21] = pts[:, POSE_POINTS + 21:]
    pts[:, POSE_POINTS + 21:] = lh
    out = pts.reshape(n, FEATURE_DIM)
    out[out == -0.0] = 0.0
    return out


def augment(x: np.ndarray, rng: np.random.Generator, p_mirror: float = 0.5) -> np.ndarray:
    """Random geometric + temporal augmentation on ONE (SEQ_LEN, 201) sample."""
    n = len(x)
    zero_mask = (x == 0)
    pts = x.reshape(n, -1, COORDS).copy()

    # rotation (+-15 deg) around z, scale (0.85-1.15), shift (+-0.15)
    th = np.deg2rad(rng.uniform(-15, 15))
    rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]], np.float32)
    pts[..., :2] = pts[..., :2] @ rot.T
    pts *= rng.uniform(0.85, 1.15)
    pts[..., :2] += rng.uniform(-0.15, 0.15, size=2)
    pts += rng.normal(0, 0.01, size=pts.shape)          # jitter

    out = pts.reshape(n, FEATURE_DIM).astype(np.float32)
    out[zero_mask] = 0.0                                 # keep "missing" as 0

    # temporal crop: cut up to 15% at the start and end. Live clips are never
    # trimmed as neatly as the dataset videos, so the model must tolerate it.
    if rng.random() < 0.7:
        a = rng.integers(0, int(0.15 * n) + 1)
        b = n - rng.integers(0, int(0.15 * n) + 1)
        out = resample(out[a:b], n)

    # temporal: random speed change (0.8x-1.2x) then back to SEQ_LEN
    speed = rng.uniform(0.8, 1.2)
    m = max(int(round(n * speed)), 2)
    src = np.clip(np.linspace(0, n - 1, m), 0, n - 1).round().astype(int)
    out = resample(out[src], n)

    # randomly drop a few frames' hands (simulates detection failures)
    if rng.random() < 0.3:
        k = rng.integers(1, 4)
        drop = rng.choice(n, size=k, replace=False)
        out[drop, POSE_DIM:] = 0.0

    if rng.random() < p_mirror:
        out = mirror(out)
    return out.astype(np.float32)