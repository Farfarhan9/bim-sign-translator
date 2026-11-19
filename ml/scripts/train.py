"""STAGE 3 - Train the CNN-LSTM (run in Google Colab with a GPU).

Usage:
    python scripts/train.py --data data/landmarks.npz --arch cnn_lstm --out models
    python scripts/train.py --data data/landmarks.npz --arch lstm --out models_baseline

Writes into --out:
    bim_model.keras       trained model (best val accuracy)
    labels.json           class order + preprocessing settings (needed by backend)
    splits.npz            which samples were train / val / test (for evaluate.py)
    history.png, history.json
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bimcore import config as C  # noqa: E402
from bimcore.features import augment  # noqa: E402


def make_splits(y, groups, mode, seed, val_frac=0.15, test_frac=0.15):
    from sklearn.model_selection import train_test_split, StratifiedGroupKFold
    idx = np.arange(len(y))
    n_cls = len(np.unique(y))

    if mode == "signer":
        if len(set(groups)) < 3:
            raise SystemExit("--split signer needs >= 3 signer groups (see --group-regex).")
        k = max(3, int(round(1 / test_frac)))
        sgk = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
        trv, te = next(sgk.split(idx, y, groups))
        sgk2 = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed + 1)
        tr_i, va_i = next(sgk2.split(trv, y[trv], groups[trv]))
        return trv[tr_i], trv[va_i], te

    # random stratified split; make sure every class can appear in val/test
    n_te = max(int(round(test_frac * len(y))), n_cls)
    n_va = max(int(round(val_frac * len(y))), n_cls)
    counts = np.bincount(y)
    if counts.min() < 3:
        bad = np.where(counts < 3)[0]
        raise SystemExit(f"Classes {bad.tolist()} have < 3 videos; add data or drop them.")
    trv, te = train_test_split(idx, test_size=n_te, stratify=y, random_state=seed)
    tr, va = train_test_split(trv, test_size=n_va, stratify=y[trv], random_state=seed)
    return tr, va, te


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/landmarks.npz")
    ap.add_argument("--out", default="models")
    ap.add_argument("--arch", default="cnn_lstm", choices=["cnn_lstm", "lstm"])
    ap.add_argument("--split", default="random", choices=["random", "signer"])
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--no-mirror", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    import tensorflow as tf
    from tensorflow import keras
    from bimcore.model import ARCHS

    tf.keras.utils.set_random_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)

    d = np.load(a.data, allow_pickle=False)
    X, y = d["X"], d["y"]
    classes = [str(c) for c in d["classes"]]
    groups = d["groups"] if "groups" in d.files else np.array(["all"] * len(y))
    n_cls = len(classes)
    print(f"X={X.shape}  classes={n_cls}  per-class min={np.bincount(y).min()}")

    tr, va, te = make_splits(y, groups, a.split, a.seed)
    np.savez(os.path.join(a.out, "splits.npz"), train=tr, val=va, test=te)
    print(f"train={len(tr)} val={len(va)} test={len(te)}")

    rng = np.random.default_rng(a.seed)
    p_mirror = 0.0 if a.no_mirror else 0.5

    def aug_np(x):
        return augment(x, rng, p_mirror)

    def aug_tf(x, lab):
        x = tf.numpy_function(aug_np, [x], tf.float32)
        x.set_shape((C.SEQ_LEN, C.FEATURE_DIM))
        return x, lab

    Y = keras.utils.to_categorical(y, n_cls).astype(np.float32)
    train_ds = (tf.data.Dataset.from_tensor_slices((X[tr], Y[tr]))
                .shuffle(len(tr), seed=a.seed, reshuffle_each_iteration=True)
                .map(aug_tf, num_parallel_calls=tf.data.AUTOTUNE)
                .batch(a.batch).prefetch(tf.data.AUTOTUNE))
    val_ds = tf.data.Dataset.from_tensor_slices((X[va], Y[va])).batch(a.batch)

    model = ARCHS[a.arch](n_cls)
    model.summary()
    model.compile(optimizer=keras.optimizers.Adam(a.lr),
                  loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
                  metrics=["accuracy"])

    ckpt = os.path.join(a.out, "bim_model.keras")
    cbs = [
        keras.callbacks.ModelCheckpoint(ckpt, monitor="val_accuracy", save_best_only=True),
        keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=50,
                                      restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=15,
                                          min_lr=1e-5),
    ]
    hist = model.fit(train_ds, validation_data=val_ds, epochs=a.epochs, callbacks=cbs,
                     verbose=2)

    model = keras.models.load_model(ckpt)
    te_loss, te_acc = model.evaluate(X[te], Y[te], verbose=0)
    print(f"\nTEST accuracy = {te_acc:.4f}  (run evaluate.py for full metrics)")

    meta = dict(classes=classes, arch=a.arch, seq_len=C.SEQ_LEN, feature_dim=C.FEATURE_DIM,
                max_frames=C.MAX_FRAMES, frame_width=C.FRAME_WIDTH, split=a.split,
                test_accuracy=float(te_acc), tf_version=tf.__version__)
    with open(os.path.join(a.out, "labels.json"), "w") as fh:
        json.dump(meta, fh, indent=2)
    h = {k: [float(v) for v in vs] for k, vs in hist.history.items()}
    with open(os.path.join(a.out, "history.json"), "w") as fh:
        json.dump(h, fh)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for k, axi in (("accuracy", ax[0]), ("loss", ax[1])):
        axi.plot(h[k], label="train")
        axi.plot(h["val_" + k], label="validation")
        axi.set_title(k)
        axi.set_xlabel("epoch")
        axi.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "history.png"), dpi=150)
    print("Saved model + labels.json + history.png in", a.out)


if __name__ == "__main__":
    main()
