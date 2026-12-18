"""STAGE 3 - Train the CNN-LSTM (run in Google Colab with a GPU).

Usage:
    python scripts/train.py --data data/landmarks.npz --arch cnn_lstm --out models
    python scripts/train.py --data data/landmarks.npz --arch lstm --out models_baseline

    # use the dataset authors' OFFICIAL test set (recommended for the thesis):
    python scripts/train.py --data data/landmarks.npz --arch cnn_lstm --out models/cnn_lstm_official \
        --split official --test-list data/official_test.txt

Improvement options (all default to the baseline behaviour):
    --features base+local+vel   extra features (see bimcore/featuresets.py)
    --aug v2                    signer-variation augmentation
    --val-signer auto           LOSO: validate on a different, unseen signer
    --arch cnn_lstm_small       smaller model
An existing model folder is never overwritten (use a new --out, or --overwrite).

Split modes:
    random    stratified 70/15/15 (train/val/test), seed 42
    official  test = clips listed in --test-list (e.g. the 160 official test clips);
              val  = --val-frac of the remaining clips (stratified), rest = train
    signer    whole signers held out. Signers are read from the file names
              (<signer>_<class>_<a|b|c>.mp4, e.g. Sue_mum_14_a.mp4).
              --holdout-signer Albert  -> test = every clip by Albert
              (run once per signer = leave-one-signer-out cross-validation)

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
from bimcore.featuresets import augment_v2, derive, feature_dim, parse_spec  # noqa: E402

ARCH_NAMES = ["cnn_lstm", "lstm", "cnn_lstm_small"]


def _key(path):
    """'.../14/abc.mp4' -> ('14', 'abc')  (class folder, file stem)"""
    path = str(path).replace("\\", "/")
    parent = os.path.basename(os.path.dirname(path))
    stem = os.path.splitext(os.path.basename(path))[0]
    return parent, stem


DEFAULT_SIGNER_REGEX = r"^(.+)_(\d+)_([A-Za-z]+)$"     # Sue_mum_14_a -> Sue_mum


def signers_from_paths(paths, regex=DEFAULT_SIGNER_REGEX):
    """Signer name of every sample, taken from its file name."""
    import re
    rx = re.compile(regex)
    out = []
    for p in paths:
        m = rx.match(_key(p)[1])
        out.append(m.group(1) if m else "unknown")
    return np.array(out)


def print_signer_table(groups, tr, va, te):
    names = sorted(set(groups.tolist()))
    print(f"\n{'signer':12s}{'train':>7s}{'val':>6s}{'test':>6s}")
    for n in names:
        c = [int((groups[ix] == n).sum()) for ix in (tr, va, te)]
        print(f"{n:12s}{c[0]:7d}{c[1]:6d}{c[2]:6d}")
    overlap = set(groups[te].tolist()) & set(groups[tr].tolist())
    print("test signers also in train:", sorted(overlap) if overlap else "NONE (signer-independent)")


def official_test_indices(paths, list_file):
    """Match the lines of list_file (paths like '14/abc.mp4') to the samples in
    landmarks.npz. Matches on (class folder, file name); falls back to the file
    name alone when that is unique."""
    wanted = [l.strip() for l in open(list_file, encoding="utf-8") if l.strip()]
    by_full, by_stem = {}, {}
    for i, p in enumerate(paths):
        k = _key(p)
        by_full[k] = i
        by_stem.setdefault(k[1], []).append(i)

    idx, missing, ambiguous = [], [], []
    for w in wanted:
        k = _key(w)
        if k in by_full:
            idx.append(by_full[k])
        elif len(by_stem.get(k[1], [])) == 1:
            idx.append(by_stem[k[1]][0])
        elif k[1] in by_stem:
            ambiguous.append(w)
        else:
            missing.append(w)
    idx = sorted(set(idx))
    print(f"official test list: {len(wanted)} lines -> matched {len(idx)} samples "
          f"| not found {len(missing)} | ambiguous {len(ambiguous)}")
    for w in (missing + ambiguous)[:10]:
        print("   unmatched:", w)
    if missing or ambiguous:
        raise SystemExit("Fix the test list (see unmatched lines above) before training. "
                         "Compare its lines with the 'paths' stored in landmarks.npz.")
    return np.array(idx)


def make_splits(y, groups, mode, seed, val_frac=0.15, test_frac=0.15,
                paths=None, test_list=None, holdout=None, val_signer=None):
    from sklearn.model_selection import train_test_split, StratifiedGroupKFold
    idx = np.arange(len(y))
    n_cls = len(np.unique(y))

    if mode == "official":
        if not test_list:
            raise SystemExit("--split official needs --test-list")
        te = official_test_indices(paths, test_list)
        rest = np.setdiff1d(idx, te)
        missing_cls = sorted(set(range(n_cls)) - set(y[te].tolist()))
        if missing_cls:
            print(f"WARNING: classes {missing_cls} have no official test clips")
        n_va = max(int(round(val_frac * len(rest))), n_cls)
        tr, va = train_test_split(rest, test_size=n_va, stratify=y[rest], random_state=seed)
        return tr, va, te

    if mode == "signer" and holdout:
        te = idx[groups == holdout]
        if len(te) == 0:
            raise SystemExit(f"No clips for signer '{holdout}'. Signers: {sorted(set(groups.tolist()))}")
        rest = np.setdiff1d(idx, te)
        missing_cls = sorted(set(range(n_cls)) - set(y[te].tolist()))
        if missing_cls:
            print(f"NOTE: {holdout} has no clips for classes {missing_cls} (they are not tested)")
        if val_signer and val_signer != "none":
            # signer-independent validation: model selection never sees the
            # validation person in training either, like the real test.
            names = sorted(set(groups.tolist()) - {holdout})
            if val_signer == "auto":
                allnames = sorted(set(groups.tolist()))
                val_signer = allnames[(allnames.index(holdout) + 1) % len(allnames)]
                if val_signer == holdout:
                    raise SystemExit("need at least 3 signers for --val-signer")
            if val_signer not in names:
                raise SystemExit(f"--val-signer must be one of {names} or 'auto'")
            va = idx[groups == val_signer]
            tr = np.setdiff1d(rest, va)
            print(f"validation signer: {val_signer}")
            return tr, va, te
        n_va = max(int(round(val_frac * len(rest))), n_cls)
        tr, va = train_test_split(rest, test_size=n_va, stratify=y[rest], random_state=seed)
        return tr, va, te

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
    ap.add_argument("--arch", default="cnn_lstm", choices=ARCH_NAMES)
    ap.add_argument("--features", default="base",
                    help="feature set, e.g. base | base+local+vel | base+local+face+vel")
    ap.add_argument("--aug", default="v1", choices=["v1", "v2"],
                    help="v1 = baseline augmentation, v2 = signer-variation augmentation")
    ap.add_argument("--val-signer", default="none",
                    help="LOSO only: none (random val from training signers) | auto | <name>")
    ap.add_argument("--overwrite", action="store_true",
                    help="allow writing into a folder that already has a trained model")
    ap.add_argument("--split", default="random", choices=["random", "official", "signer"])
    ap.add_argument("--test-list", default=None,
                    help="text file, one test video per line like '14/abc.mp4' (for --split official)")
    ap.add_argument("--holdout-signer", default=None,
                    help="with --split signer: test on this signer only, e.g. Albert")
    ap.add_argument("--signer-regex", default=DEFAULT_SIGNER_REGEX,
                    help="regex on the file name; group 1 = signer name")
    ap.add_argument("--val-frac", type=float, default=0.15,
                    help="validation share of the non-test clips (official) or of all clips (random)")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--no-mirror", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    import tensorflow as tf
    from tensorflow import keras
    from bimcore.model import ARCHS

    parse_spec(a.features)                                   # fail early on typos
    if os.path.exists(os.path.join(a.out, "bim_model.keras")) and not a.overwrite:
        raise SystemExit(f"{a.out} already contains a trained model. Use a new --out "
                         "(your baseline is protected) or pass --overwrite.")
    tf.keras.utils.set_random_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)

    d = np.load(a.data, allow_pickle=False)
    X, y = d["X"], d["y"]
    classes = [str(c) for c in d["classes"]]
    groups = d["groups"] if "groups" in d.files else np.array(["all"] * len(y))
    n_cls = len(classes)
    print(f"X={X.shape}  classes={n_cls}  per-class min={np.bincount(y).min()}")

    paths = d["paths"] if "paths" in d.files else None
    if paths is not None:
        sg = signers_from_paths(paths, a.signer_regex)
        if (sg != "unknown").mean() > 0.9:          # file names follow <signer>_<class>_<x>
            groups = sg
    tr, va, te = make_splits(y, groups, a.split, a.seed, val_frac=a.val_frac,
                             paths=paths, test_list=a.test_list, holdout=a.holdout_signer,
                             val_signer=a.val_signer if a.split == "signer" else None)
    if len(set(groups.tolist())) > 1:
        print_signer_table(groups, tr, va, te)
    np.savez(os.path.join(a.out, "splits.npz"), train=tr, val=va, test=te)
    print(f"train={len(tr)} val={len(va)} test={len(te)}  "
          f"(test per class: min={np.bincount(y[te], minlength=n_cls).min()}, "
          f"max={np.bincount(y[te], minlength=n_cls).max()})")

    rng = np.random.default_rng(a.seed)
    p_mirror = 0.0 if a.no_mirror else 0.5

    aug_fn = augment_v2 if a.aug == "v2" else augment
    feat_dim = feature_dim(a.features)
    print(f"features={a.features} ({feat_dim} per frame)  aug={a.aug}  arch={a.arch}")

    def aug_np(x):
        # augment the 201 base features, THEN compute derived features
        return derive(aug_fn(x, rng, p_mirror), a.features)

    def aug_tf(x, lab):
        x = tf.numpy_function(aug_np, [x], tf.float32)
        x.set_shape((C.SEQ_LEN, feat_dim))
        return x, lab

    Y = keras.utils.to_categorical(y, n_cls).astype(np.float32)
    train_ds = (tf.data.Dataset.from_tensor_slices((X[tr], Y[tr]))
                .shuffle(len(tr), seed=a.seed, reshuffle_each_iteration=True)
                .map(aug_tf, num_parallel_calls=tf.data.AUTOTUNE)
                .batch(a.batch).prefetch(tf.data.AUTOTUNE))
    val_ds = tf.data.Dataset.from_tensor_slices((derive(X[va], a.features), Y[va])).batch(a.batch)

    model = ARCHS[a.arch](n_cls, feat=feat_dim)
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
    te_loss, te_acc = model.evaluate(derive(X[te], a.features), Y[te], verbose=0)
    print(f"\nTEST accuracy = {te_acc:.4f}  (run evaluate.py for full metrics)")

    meta = dict(classes=classes, arch=a.arch, seq_len=C.SEQ_LEN, feature_dim=feat_dim,
                feature_set=a.features, aug=a.aug, seed=a.seed,
                val_signer=a.val_signer if a.split == "signer" else None,
                max_frames=C.MAX_FRAMES, frame_width=C.FRAME_WIDTH, split=a.split,
                test_list=os.path.basename(a.test_list) if a.test_list else None,
                holdout_signer=a.holdout_signer,
                n_train=int(len(tr)), n_val=int(len(va)), n_test=int(len(te)),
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
