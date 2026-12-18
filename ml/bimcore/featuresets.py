"""Opt-in improvements on top of the baseline pipeline (pure NumPy).

Nothing here changes the baseline: a model trained with feature set "base"
and augmentation "v1" behaves exactly as before.

1. aspect_factor()   frame-shape correction (used inside LandmarkExtractor)
2. derive()          extra per-frame features computed from the 201 base features
3. augment_v2()      signer-variation augmentation (replaces the no-op speed step)
4. predict_tta()     mirror test-time augmentation

Feature-set spec = tokens joined by "+", in any order, e.g.
    "base"                    baseline 201 features (default)
    "base+local+vel"          + wrist-relative hand shape + velocity
    "base+local+face+vel"     + fingertip-to-face offsets
    "...+noz"                 drop all z (depth) values, which MediaPipe estimates poorly
"""
import numpy as np

from .config import POSE_POINTS, HAND_POINTS, COORDS, FEATURE_DIM, POSE_DIM
from .features import mirror, resample

# ------------------------------------------------------------------ 1. aspect
# All dataset videos are 1920x1080. MediaPipe returns x as a fraction of the
# frame WIDTH and y as a fraction of the HEIGHT, so the same body pose gives
# different numbers in a 4:3 webcam or a 9:16 phone video. We rescale x (and
# z, which MediaPipe expresses in x units) so every frame looks like 16:9.
REF_ASPECT = 16 / 9


def aspect_factor(width: int, height: int) -> float:
    return (width / height) / REF_ASPECT


def correct_aspect(raw: np.ndarray, width: int, height: int) -> np.ndarray:
    """raw (n, 201) image-normalised landmarks -> same, as if filmed in 16:9."""
    k = aspect_factor(width, height)
    if abs(k - 1.0) < 1e-6:
        return raw
    raw = raw.copy()
    raw[:, 0::3] *= k      # x
    raw[:, 2::3] *= k      # z
    return raw


# ------------------------------------------------------------------ 2. derive
N_PTS = FEATURE_DIM // COORDS                     # 67
HAND_START = (POSE_POINTS, POSE_POINTS + HAND_POINTS)
NOSE, L_EYE, R_EYE, MOUTH_L, MOUTH_R = 0, 2, 5, 9, 10
TIP_IDS = (0, 4, 8, 12)                           # wrist, thumb, index, middle tip
VALID_TOKENS = ("base", "local", "face", "vel", "acc", "noz")


def parse_spec(spec: str):
    toks = [t.strip() for t in (spec or "base").split("+") if t.strip()]
    bad = [t for t in toks if t not in VALID_TOKENS]
    if bad:
        raise ValueError(f"unknown feature tokens {bad}; valid: {VALID_TOKENS}")
    return set(toks)


def _present(p):
    """p (..., P, 3) -> bool (..., P): a point is missing when all coords are 0."""
    return np.any(p != 0, axis=-1)


def derive(x: np.ndarray, spec: str = "base") -> np.ndarray:
    """x (T, 201) or (N, T, 201) baseline features -> (..., T, D) model input."""
    toks = parse_spec(spec)
    if toks <= {"base"}:
        return x.astype(np.float32)
    single = x.ndim == 2
    if single:
        x = x[None]
    N, T = x.shape[:2]
    pts = x.reshape(N, T, N_PTS, COORDS).astype(np.float32)
    keep = 2 if "noz" in toks else 3
    parts = []

    if "base" in toks:
        parts.append(pts[..., :keep].reshape(N, T, -1))

    if "local" in toks:              # hand shape, independent of arm position / hand size
        for s in HAND_START:
            h = pts[:, :, s:s + HAND_POINTS, :]
            ok = _present(h).any(-1)[..., None, None]                 # hand present this frame
            wrist = h[:, :, :1, :]
            size = np.linalg.norm(h[:, :, 9, :2] - h[:, :, 0, :2], axis=-1)[..., None, None]
            loc = (h - wrist) / np.maximum(size, 1e-3)
            loc = np.where(ok, loc, 0.0)[:, :, 1:, :keep]               # wrist is always 0 -> drop
            parts.append(np.clip(loc, -5, 5).reshape(N, T, -1))

    if "face" in toks:               # where the hand is relative to nose / eyes / mouth
        face = pts[:, :, [NOSE], :2]
        eyes = (pts[:, :, [L_EYE], :2] + pts[:, :, [R_EYE], :2]) / 2
        mouth = (pts[:, :, [MOUTH_L], :2] + pts[:, :, [MOUTH_R], :2]) / 2
        refs = np.concatenate([face, eyes, mouth], axis=2)              # (N,T,3,2)
        ref_ok = _present(pts[:, :, [NOSE], :]).all(-1)[..., None, None, None]
        for s in HAND_START:
            tips = pts[:, :, [s + i for i in TIP_IDS], :2]               # (N,T,4,2)
            ok = _present(pts[:, :, s:s + HAND_POINTS, :]).any(-1)[..., None, None, None]
            off = tips[:, :, :, None, :] - refs[:, :, None, :, :]        # (N,T,4,3,2)
            off = np.where(ok & ref_ok, off, 0.0)
            parts.append(off.reshape(N, T, -1))

    if "vel" in toks or "acc" in toks:
        p = pts[..., :keep]
        ok = _present(pts)[..., None]
        v = np.zeros_like(p)
        v[:, 1:] = (p[:, 1:] - p[:, :-1]) * (ok[:, 1:] & ok[:, :-1])
        if "vel" in toks:
            parts.append(np.clip(v.reshape(N, T, -1) * 5.0, -10, 10))   # x5: similar magnitude to positions
        if "acc" in toks:
            a = np.zeros_like(v)
            a[:, 1:] = v[:, 1:] - v[:, :-1]
            parts.append(np.clip(a.reshape(N, T, -1) * 10.0, -10, 10))

    out = np.concatenate(parts, axis=-1).astype(np.float32)
    return out[0] if single else out


def feature_dim(spec: str = "base") -> int:
    return int(derive(np.zeros((2, FEATURE_DIM), np.float32), spec).shape[-1])


# ------------------------------------------------------------- 3. augment_v2
def _time_warp(x, rng, strength=0.25):
    """Non-uniform speed change (e.g. slow start, fast end). The baseline's
    global speed step is undone by resampling to 30 frames, so it had no effect."""
    n = len(x)
    g = np.exp(rng.uniform(-strength, strength))        # gamma 0.78 - 1.28
    u = np.linspace(0, 1, n) ** g
    return x[np.clip((u * (n - 1)).round().astype(int), 0, n - 1)]


def augment_v2(x: np.ndarray, rng: np.random.Generator, p_mirror: float = 0.5) -> np.ndarray:
    """Signer-variation augmentation on ONE (T, 201) baseline sample.

    Simulates what differs between people and cameras, without changing what
    the sign means: body proportions and camera angle (anisotropic scale,
    shear, small rotation), hand size and wrist angle (per-hand transform
    around the wrist), timing (temporal crop + non-uniform time warp), and
    detection noise (jitter, dropped hands). Missing points stay 0."""
    n = len(x)
    pts = x.reshape(n, N_PTS, COORDS).copy()
    ok = _present(pts)                                     # (n, 67)

    # whole body: rotation +-10 deg, anisotropic scale (camera pitch/yaw, body
    # proportions), shear, shift
    th = np.deg2rad(rng.uniform(-10, 10))
    sx, sy = rng.uniform(0.85, 1.15), rng.uniform(0.85, 1.15)
    sh = rng.uniform(-0.1, 0.1)
    A = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]) @ \
        np.array([[sx, sh], [0.0, sy]])
    pts[..., :2] = pts[..., :2] @ A.T.astype(np.float32)
    pts[..., :2] += rng.uniform(-0.1, 0.1, size=2)

    # each hand: size +-15 %, rotation +-10 deg around its own wrist, small offset
    for s in HAND_START:
        h = pts[:, s:s + HAND_POINTS, :2]
        wrist = h[:, :1, :]
        a = np.deg2rad(rng.uniform(-10, 10))
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], np.float32)
        h = (h - wrist) @ R.T * rng.uniform(0.85, 1.15) + wrist
        h += rng.uniform(-0.04, 0.04, size=2).astype(np.float32)
        pts[:, s:s + HAND_POINTS, :2] = h

    pts += rng.normal(0, 0.01, size=pts.shape).astype(np.float32)
    pts[~ok] = 0.0
    out = pts.reshape(n, FEATURE_DIM).astype(np.float32)

    # temporal crop (same as v1) + real time warp
    if rng.random() < 0.7:
        a_ = rng.integers(0, int(0.15 * n) + 1)
        b_ = n - rng.integers(0, int(0.15 * n) + 1)
        out = resample(out[a_:b_], n)
    if rng.random() < 0.8:
        out = _time_warp(out, rng)

    if rng.random() < 0.3:                                 # detection failures
        k = rng.integers(1, 4)
        out[rng.choice(n, size=k, replace=False), POSE_DIM:] = 0.0

    if rng.random() < p_mirror:
        out = mirror(out)
    return out.astype(np.float32)


# --------------------------------------------------------------------- 4. TTA
def predict_tta(model, X: np.ndarray, spec: str = "base", tta: str = "none",
                batch_size: int = 64) -> np.ndarray:
    """X (N, T, 201) baseline features -> class probabilities (N, C).
    tta='mirror' averages the prediction of the clip and its mirror image."""
    p = model.predict(derive(X, spec), batch_size=batch_size, verbose=0)
    if tta == "mirror":
        Xm = np.stack([mirror(x) for x in X])
        p = (p + model.predict(derive(Xm, spec), batch_size=batch_size, verbose=0)) / 2
    return p
