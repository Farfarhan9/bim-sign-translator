"""Find out WHY a live clip is misrecognised by comparing it with the dataset.

Run it in Colab (the dataset landmarks are on Drive) or on the laptop.

    python scripts/diagnose_clip.py my_recordings/Gigi/1763612345.mp4 \
        --expect Gigi --data $OUT/landmarks.npz --raw-dir $OUT/raw \
        --model-dir $MODELS/cnn_lstm --out diag_gigi.png

It prints and plots:
  1. FRAMING  - how big/where you are in the picture vs the dataset signers
                (shoulder width, nose height, hips visible, hands visible)
  2. MIRROR   - prediction of the clip as-is and mirrored (tests left/right issues)
  3. LOCATION - fingertip height relative to the NOSE over time, for your clip
                vs dataset clips of the expected sign and of the predicted sign.
                Signs like Gigi/Mulut/Lidah/Mata/Kepala differ mainly here.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bimcore.config import POSE_DIM, HAND_DIM  # noqa: E402
from bimcore.features import raw_to_model_input, hand_presence_ratio, mirror  # noqa: E402
from bimcore.featuresets import derive  # noqa: E402
from bimcore.landmarks import LandmarkExtractor  # noqa: E402

NOSE, LS, RS, LH_IP, RH_IP = 0, 11, 12, 23, 24


def framing(raw):
    """Stats in IMAGE coordinates (0-1) from a raw (n,201) array."""
    p = raw[:, :POSE_DIM].reshape(len(raw), -1, 3)
    ok = ~np.isnan(p[:, LS, 0])
    if not ok.any():
        return None
    p = p[ok]
    sw = np.linalg.norm(p[:, LS, :2] - p[:, RS, :2], axis=1)
    return dict(
        shoulder_width=float(np.median(sw)),
        shoulder_y=float(np.median((p[:, LS, 1] + p[:, RS, 1]) / 2)),
        nose_y=float(np.median(p[:, NOSE, 1])),
        hips_in_frame=float(np.mean((p[:, LH_IP, 1] < 1.0) & (p[:, RH_IP, 1] < 1.0))),
        hands_visible=hand_presence_ratio(raw))


def tip_rel_nose(x):
    """Index fingertip (hand point 8) height above the nose, in shoulder widths,
    for the more-visible hand. x = model input (T, 201), already normalised."""
    best, curve = -1, None
    for slot in (0, 1):
        s = POSE_DIM + slot * HAND_DIM
        tip_y = x[:, s + 8 * 3 + 1]
        present = np.any(x[:, s:s + HAND_DIM] != 0, axis=1)
        if present.sum() > best:
            best = present.sum()
            curve = np.where(present, x[:, NOSE * 3 + 1] - tip_y, np.nan)   # + = above nose
    return curve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--expect", required=True, help="the sign you actually performed")
    ap.add_argument("--data", default="data/landmarks.npz")
    ap.add_argument("--raw-dir", default="data/raw")
    ap.add_argument("--model-dir", default="models/cnn_lstm")
    ap.add_argument("--out", default="diagnose.png")
    a = ap.parse_args()

    from tensorflow import keras
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    meta = json.load(open(os.path.join(a.model_dir, "labels.json")))
    classes = meta["classes"]
    model = keras.models.load_model(os.path.join(a.model_dir, "bim_model.keras"))
    d = np.load(a.data)
    X, y = d["X"], d["y"]
    if a.expect not in classes:
        raise SystemExit(f"--expect must be one of: {classes}")
    ci = classes.index(a.expect)

    ext = LandmarkExtractor()
    raw = ext.extract_video(a.video)
    ext.close()
    x = raw_to_model_input(raw)

    # ---------------------------------------------------------- 1. framing
    mine = framing(raw)
    ds = [framing(np.load(f)) for f in glob.glob(os.path.join(a.raw_dir, a.expect, "*.npy"))[:40]]
    ds = [f for f in ds if f]
    print("\n1) FRAMING (image coords: 0 = top/left, 1 = bottom/right)")
    if mine is None:
        print("   Your shoulders were NOT detected at all -> move back / raise the camera.")
    elif ds:
        print(f"   {'':16s}{'you':>8s}{'dataset':>10s}")
        for k in mine:
            ref = np.median([f[k] for f in ds])
            flag = "  <-- very different" if abs(mine[k] - ref) > max(0.25 * abs(ref), 0.08) else ""
            print(f"   {k:16s}{mine[k]:8.2f}{ref:10.2f}{flag}")
    else:
        print(f"   (no raw files in {a.raw_dir}/{a.expect} - skipped)")

    # ---------------------------------------------------------- 2. mirror
    def top3(inp):
        p = model.predict(derive(inp, meta.get("feature_set", "base"))[None], verbose=0)[0]
        return [(classes[i], round(float(p[i]), 3)) for i in np.argsort(p)[::-1][:3]], p

    t_norm, p_norm = top3(x)
    t_mir, _ = top3(mirror(x))
    print("\n2) PREDICTION")
    print("   as recorded:", t_norm)
    print("   mirrored   :", t_mir)
    print(f"   probability of '{a.expect}': {p_norm[ci]:.3f}")
    if t_mir[0][0] == a.expect and t_norm[0][0] != a.expect:
        print("   -> Mirrored is correct: a left/right (handedness / flip) problem.")

    # ---------------------------------------------------------- 3. location over time
    pred = t_norm[0][0]
    pi = classes.index(pred)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    t = np.arange(len(x))
    groups = [(a.expect, ci, "tab:green")] + ([(pred, pi, "tab:red")] if pi != ci else [])
    for lab, idx, col in groups:
        curves = [tip_rel_nose(X[i]) for i in np.where(y == idx)[0][:15]]
        for k, c in enumerate(curves):
            ax.plot(t, c, color=col, alpha=0.25, label=f"dataset '{lab}'" if k == 0 else None)
    me = tip_rel_nose(x)
    ax.plot(t, me, color="black", lw=3, label="your clip")
    ax.axhline(0, color="gray", ls="--", lw=1)
    ax.text(0, 0.02, "nose level", color="gray")
    ax.set_xlabel("time step (clip resampled to 30)")
    ax.set_ylabel("fingertip height above nose\n(shoulder widths)")
    ax.set_title(f"You signed '{a.expect}', model said '{pred}'")
    ax.legend()
    fig.tight_layout()
    fig.savefig(a.out, dpi=130)

    ds_mean = np.nanmean([np.nanmedian(tip_rel_nose(X[i])) for i in np.where(y == ci)[0]])
    print("\n3) LOCATION: median fingertip height above nose (shoulder widths)")
    print(f"   you: {np.nanmedian(me):+.2f}   dataset '{a.expect}': {ds_mean:+.2f}")
    print(f"   plot saved -> {a.out}\n")


if __name__ == "__main__":
    main()
