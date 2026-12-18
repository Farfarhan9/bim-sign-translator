"""STAGE 4 - Evaluation for Objective 3 (accuracy, precision, recall, F1,
confusion matrix, model inference time).

Usage:
    python scripts/evaluate.py --data data/landmarks.npz --model-dir models

Options:
    --tta mirror   average the prediction of each clip and its mirror image
                   (no retraining; can be run on your existing models)
    --tag NAME     suffix for the output files, e.g. eval_metrics_NAME.json
Existing result files are never overwritten unless you pass --overwrite.

Writes into --model-dir:
    eval_report.txt         sklearn classification report (per class)
    eval_metrics.json       headline numbers (put these in Chapter 5)
    confusion_matrix.png
    most_confused.csv       top confused pairs (discuss these in Chapter 5)
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bimcore.featuresets import predict_tta  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/landmarks.npz")
    ap.add_argument("--model-dir", default="models")
    ap.add_argument("--subset", default="test", choices=["test", "val", "train"])
    ap.add_argument("--tta", default="none", choices=["none", "mirror"])
    ap.add_argument("--tag", default=None, help="output suffix (default: '' or 'tta')")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    tag = a.tag if a.tag is not None else ("tta" if a.tta != "none" else "")
    sfx = f"_{tag}" if tag else ""
    out_metrics = os.path.join(a.model_dir, f"eval_metrics{sfx}.json")
    if os.path.exists(out_metrics) and not a.overwrite:
        raise SystemExit(f"{out_metrics} exists. Use --tag NAME or --overwrite.")

    from tensorflow import keras
    from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                                 classification_report, confusion_matrix,
                                 top_k_accuracy_score)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = np.load(a.data)
    X, y = d["X"], d["y"]
    classes = [str(c) for c in d["classes"]]
    idx = np.load(os.path.join(a.model_dir, "splits.npz"))[a.subset]
    model = keras.models.load_model(os.path.join(a.model_dir, "bim_model.keras"))
    meta = json.load(open(os.path.join(a.model_dir, "labels.json")))
    spec = meta.get("feature_set", "base")          # old models: base features

    probs = predict_tta(model, X[idx], spec, a.tta)
    pred = probs.argmax(1)
    yt = y[idx]
    labels = list(range(len(classes)))

    acc = accuracy_score(yt, pred)
    pm, rm, fm, _ = precision_recall_fscore_support(yt, pred, average="macro",
                                                    labels=labels, zero_division=0)
    pw, rw, fw, _ = precision_recall_fscore_support(yt, pred, average="weighted",
                                                    labels=labels, zero_division=0)
    # macro over the classes that actually occur in this test set (matters for
    # LOSO folds where a signer has no clip of some sign)
    present = sorted(set(yt.tolist()))
    _, _, fp, _ = precision_recall_fscore_support(yt, pred, average="macro",
                                                  labels=present, zero_division=0)
    top3 = top_k_accuracy_score(yt, probs, k=3, labels=labels)

    # single-sample latency (what the backend does per request), CPU/GPU dependent
    from bimcore.featuresets import derive
    x1 = derive(X[idx[:1]], spec)
    model.predict(x1, verbose=0)
    t = time.perf_counter()
    for _ in range(50):
        model(x1, training=False)
    lat_ms = (time.perf_counter() - t) / 50 * 1000

    m = dict(subset=a.subset, n=int(len(idx)), tta=a.tta, feature_set=spec,
             accuracy=acc, top3_accuracy=top3,
             precision_macro=pm, recall_macro=rm, f1_macro=fm,
             f1_macro_present_classes=fp, n_classes_present=len(present),
             precision_weighted=pw, recall_weighted=rw, f1_weighted=fw,
             model_latency_ms=lat_ms)
    m = {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in m.items()}
    print(json.dumps(m, indent=2))
    with open(out_metrics, "w") as fh:
        json.dump(m, fh, indent=2)

    rep = classification_report(yt, pred, labels=labels, target_names=classes,
                                zero_division=0, digits=3)
    print(rep)
    with open(os.path.join(a.model_dir, f"eval_report{sfx}.txt"), "w") as fh:
        fh.write(rep)

    cm = confusion_matrix(yt, pred, labels=labels)
    size = max(8, len(classes) * 0.28)
    fig, ax = plt.subplots(figsize=(size, size))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(labels)
    ax.set_yticks(labels)
    ax.set_xticklabels(classes, rotation=90, fontsize=7)
    ax.set_yticklabels(classes, fontsize=7)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion matrix ({a.subset}, acc={acc:.3f})")
    for i in range(len(classes)):
        for j in range(len(classes)):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=6,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(os.path.join(a.model_dir, f"confusion_matrix{sfx}.png"), dpi=200)

    off = cm.copy()
    np.fill_diagonal(off, 0)
    pairs = sorted(((off[i, j], classes[i], classes[j]) for i in labels for j in labels
                    if off[i, j]), reverse=True)[:15]
    with open(os.path.join(a.model_dir, f"most_confused{sfx}.csv"), "w") as fh:
        fh.write("count,actual,predicted\n")
        for c, t_, p_ in pairs:
            fh.write(f"{c},{t_},{p_}\n")
    print(f"Saved eval_metrics{sfx}.json, eval_report{sfx}.txt, confusion_matrix{sfx}.png, "
          f"most_confused{sfx}.csv")


if __name__ == "__main__":
    main()
