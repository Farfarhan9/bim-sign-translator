"""Leave-one-signer-out (LOSO) experiments: run, summarise, compare.

Every experiment uses the same 7 folds (one per signer) and the same data, so
results are directly comparable with your baseline (52.2%).

1) RUN an experiment (trains + evaluates 7 models, resumable):
    python scripts/loso.py run --data $OUT/landmarks.npz --root $MODELS/loso_exp/E3_local_vel \
        --features base+local+vel
   Any train.py option can be given: --arch --features --aug --val-signer --epochs
   --seeds 42 7 123   runs each fold with several seeds (more reliable comparison)

2) EVALUATE existing models with mirror test-time augmentation (no training):
    python scripts/loso.py eval --data $OUT/landmarks.npz --root $MODELS/loso --tta mirror

3) SUMMARISE a folder of fold models (also works on your original $MODELS/loso):
    python scripts/loso.py summary --root $MODELS/loso            [--tag tta]

4) COMPARE two experiments fold by fold:
    python scripts/loso.py compare --a $MODELS/loso --b $MODELS/loso_exp/E3_local_vel
    (append :TAG to a folder to use eval_metrics_TAG.json, e.g. $MODELS/loso:tta)
"""
import argparse
import glob
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SIGNERS = ["Albert", "Amy", "Choo", "Ernest", "Joel", "Sue", "Sue_mum"]


def _run(cmd):
    print("\n$", " ".join(cmd), flush=True)
    r = subprocess.run(cmd)
    if r.returncode != 0:
        raise SystemExit(f"command failed ({r.returncode})")


def fold_dirs(root):
    """Every sub-folder with a trained model and a holdout signer in labels.json."""
    out = []
    for lj in sorted(glob.glob(os.path.join(root, "**", "labels.json"), recursive=True)):
        d = os.path.dirname(lj)
        meta = json.load(open(lj))
        if meta.get("holdout_signer") and os.path.exists(os.path.join(d, "bim_model.keras")):
            out.append((d, meta))
    return out


def summarise(root, tag="", quiet=False):
    sfx = f"_{tag}" if tag else ""
    per = {}
    for d, meta in fold_dirs(root):
        f = os.path.join(d, f"eval_metrics{sfx}.json")
        if not os.path.exists(f):
            continue
        m = json.load(open(f))
        per.setdefault(meta["holdout_signer"], []).append(m)
    if not per:
        raise SystemExit(f"no eval_metrics{sfx}.json found under {root}")
    rows = []
    for s in sorted(per):
        ms = per[s]
        rows.append(dict(signer=s, runs=len(ms),
                         accuracy=float(np.mean([m["accuracy"] for m in ms])),
                         top3=float(np.mean([m["top3_accuracy"] for m in ms])),
                         f1=float(np.mean([m.get("f1_macro_present_classes", m["f1_macro"]) for m in ms]))))
    acc = np.array([r["accuracy"] for r in rows])
    summ = dict(root=root, tag=tag, folds=len(rows), mean_accuracy=float(acc.mean()),
                std_accuracy=float(acc.std()),
                mean_top3=float(np.mean([r["top3"] for r in rows])),
                mean_f1=float(np.mean([r["f1"] for r in rows])), per_signer=rows)
    if not quiet:
        print(f"\nLOSO summary: {root} {('[' + tag + ']') if tag else ''}")
        print(f"{'signer':10s}{'runs':>5s}{'acc':>8s}{'top3':>8s}{'f1':>8s}")
        for r in rows:
            print(f"{r['signer']:10s}{r['runs']:5d}{r['accuracy']:8.3f}{r['top3']:8.3f}{r['f1']:8.3f}")
        print(f"{'MEAN':10s}{'':5s}{summ['mean_accuracy']:8.3f}{summ['mean_top3']:8.3f}"
              f"{summ['mean_f1']:8.3f}   (accuracy std over signers {summ['std_accuracy']:.3f})")
        if len(rows) < 7:
            print(f"NOTE: only {len(rows)} of 7 folds finished")
    with open(os.path.join(root, f"loso_summary{sfx}.json"), "w") as fh:
        json.dump(summ, fh, indent=2)
    return summ


def cmd_run(a, extra):
    os.makedirs(a.root, exist_ok=True)
    for seed in a.seeds:
        for s in a.signers:
            out = os.path.join(a.root, f"{s}_seed{seed}")
            if os.path.exists(os.path.join(out, "eval_metrics.json")):
                print(f"skip {out} (done)")
                continue
            if not os.path.exists(os.path.join(out, "bim_model.keras")):
                _run([sys.executable, os.path.join(HERE, "train.py"), "--data", a.data,
                      "--split", "signer", "--holdout-signer", s, "--seed", str(seed),
                      "--out", out] + extra)
            _run([sys.executable, os.path.join(HERE, "evaluate.py"), "--data", a.data,
                  "--model-dir", out])
    summarise(a.root)


def cmd_eval(a, extra):
    for d, meta in fold_dirs(a.root):
        tag = a.tag if a.tag is not None else ("tta" if a.tta != "none" else "")
        if os.path.exists(os.path.join(d, f"eval_metrics{('_' + tag) if tag else ''}.json")):
            print(f"skip {d} (done)")
            continue
        _run([sys.executable, os.path.join(HERE, "evaluate.py"), "--data", a.data,
              "--model-dir", d, "--tta", a.tta] + (["--tag", a.tag] if a.tag is not None else []))
    summarise(a.root, a.tag if a.tag is not None else ("tta" if a.tta != "none" else ""))


def _split(spec):
    root, _, tag = spec.partition(":")
    return root, tag


def cmd_compare(a, extra):
    ra, ta = _split(a.a)
    rb, tb = _split(a.b)
    A, B = summarise(ra, ta, quiet=True), summarise(rb, tb, quiet=True)
    pa = {r["signer"]: r["accuracy"] for r in A["per_signer"]}
    pb = {r["signer"]: r["accuracy"] for r in B["per_signer"]}
    common = sorted(set(pa) & set(pb))
    print(f"\nA = {a.a}\nB = {a.b}\n")
    print(f"{'signer':10s}{'A':>8s}{'B':>8s}{'B-A':>8s}")
    diffs = []
    for s in common:
        diffs.append(pb[s] - pa[s])
        print(f"{s:10s}{pa[s]:8.3f}{pb[s]:8.3f}{diffs[-1]:+8.3f}")
    d = np.array(diffs)
    wins = int((d > 0).sum())
    print(f"\nmean A={np.mean([pa[s] for s in common]):.3f}  B={np.mean([pb[s] for s in common]):.3f}  "
          f"difference={d.mean():+.3f} (std {d.std():.3f})  B better on {wins}/{len(d)} signers")
    if len(d) >= 5:
        # exact two-sided sign test: how surprising are this many wins by chance?
        from math import comb
        n, k = len(d), max(wins, len(d) - wins)
        p = min(1.0, 2 * sum(comb(n, i) for i in range(k, n + 1)) / 2 ** n)
        print(f"sign test p = {p:.3f}  (with 7 signers, only 7/7 gives p < 0.05)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run")
    r.add_argument("--data", required=True)
    r.add_argument("--root", required=True)
    r.add_argument("--signers", nargs="+", default=SIGNERS)
    r.add_argument("--seeds", nargs="+", type=int, default=[42])

    e = sub.add_parser("eval")
    e.add_argument("--data", required=True)
    e.add_argument("--root", required=True)
    e.add_argument("--tta", default="mirror", choices=["none", "mirror"])
    e.add_argument("--tag", default=None)

    s = sub.add_parser("summary")
    s.add_argument("--root", required=True)
    s.add_argument("--tag", default="")

    c = sub.add_parser("compare")
    c.add_argument("--a", required=True)
    c.add_argument("--b", required=True)

    a, extra = ap.parse_known_args()
    if a.cmd != "run" and extra:
        raise SystemExit(f"unknown options: {extra}")
    if a.cmd == "run":
        cmd_run(a, extra)
    elif a.cmd == "eval":
        cmd_eval(a, extra)
    elif a.cmd == "summary":
        summarise(a.root, a.tag)
    else:
        cmd_compare(a, extra)


if __name__ == "__main__":
    main()
