"""Convert a trained model to TensorFlow Lite / LiteRT using ONLY built-in ops.

Why a v2: Keras LSTM layers are converted as a TensorFlow while-loop, which
often fails or needs the extra "Flex" (SELECT_TF_OPS) runtime on Android.
This script rebuilds the same network with unroll=True (the time loop is
written out step by step; after MaxPooling the LSTMs only see 15 steps, so the
model stays small). Weights are copied unchanged, so predictions are
identical up to float rounding. That is checked on real test clips.

Usage (Colab, same TF version as training):
    python scripts/export_tflite_v2.py --model-dir $MODELS/cnn_lstm_official \
        --data $OUT/landmarks.npz [--fp16]

Writes (never overwrites bim_model.keras):
    bim_model_builtin.tflite      (or bim_model_builtin_fp16.tflite)
    tflite_info(.._fp16).json     input/output shapes, ops used, accuracy check
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bimcore.featuresets import derive  # noqa: E402


def get_interpreter(content):
    try:                                   # new package name (LiteRT)
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        import tensorflow as tf
        Interpreter = tf.lite.Interpreter
    it = Interpreter(model_content=content)
    it.allocate_tensors()
    return it


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--data", default=None, help="landmarks.npz, to check accuracy vs Keras")
    ap.add_argument("--fp16", action="store_true")
    a = ap.parse_args()

    import tensorflow as tf
    from tensorflow import keras

    meta = json.load(open(os.path.join(a.model_dir, "labels.json")))
    spec = meta.get("feature_set", "base")
    model = keras.models.load_model(os.path.join(a.model_dir, "bim_model.keras"))
    T, D = model.input_shape[1], model.input_shape[2]

    def unroll(layer):
        cfg = layer.get_config()
        if isinstance(layer, (keras.layers.LSTM, keras.layers.GRU)):
            cfg["unroll"] = True
        return layer.__class__.from_config(cfg)

    m2 = keras.models.clone_model(model, clone_function=unroll)
    m2.set_weights(model.get_weights())

    # Export a SavedModel with a fixed [1, T, D] input, then convert it. (The old
    # export_tflite.py converted a concrete function directly; with Keras 3 the
    # weights then stay as variables and the .tflite fails with READ_VARIABLE.)
    import tempfile
    sm_dir = tempfile.mkdtemp(prefix="bim_savedmodel_")
    try:
        arch = keras.export.ExportArchive()
        arch.track(m2)
        arch.add_endpoint(name="serve", fn=lambda x: m2(x, training=False),
                          input_signature=[tf.TensorSpec([1, T, D], tf.float32, name="landmarks")])
        arch.write_out(sm_dir)
        conv = tf.lite.TFLiteConverter.from_saved_model(sm_dir)
    except AttributeError:                       # Keras 2 (no keras.export)
        conv = tf.lite.TFLiteConverter.from_keras_model(m2)
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]    # no Flex ops
    if a.fp16:
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        conv.target_spec.supported_types = [tf.float16]
    tfl = conv.convert()            # raises if any op is not a built-in

    name = "bim_model_builtin_fp16.tflite" if a.fp16 else "bim_model_builtin.tflite"
    out = os.path.join(a.model_dir, name)
    with open(out, "wb") as fh:
        fh.write(tfl)

    it = get_interpreter(tfl)
    inp, outp = it.get_input_details()[0], it.get_output_details()[0]
    if list(inp["shape"]) != [1, T, D]:
        it.resize_tensor_input(inp["index"], [1, T, D])
        it.allocate_tensors()
        inp, outp = it.get_input_details()[0], it.get_output_details()[0]
    ops = sorted({op["op_name"] for op in it._get_ops_details()} - {"DELEGATE"}) \
        if hasattr(it, "_get_ops_details") else []
    info = dict(file=name, size_mb=round(len(tfl) / 1e6, 3),
                input=dict(name=inp["name"], shape=inp["shape"].tolist(), dtype=str(inp["dtype"])),
                output=dict(name=outp["name"], shape=outp["shape"].tolist(), dtype=str(outp["dtype"])),
                ops=ops, feature_set=spec, num_classes=len(meta["classes"]),
                note="Input = derive(raw_to_model_input(raw), feature_set). The phone must "
                     "reproduce that preprocessing exactly (see AUDIT_REPORT.md).")

    # check against Keras on real clips
    if a.data:
        d = np.load(a.data)
        te = np.load(os.path.join(a.model_dir, "splits.npz"))["test"]
        X = derive(d["X"][te], spec)
        kp = model.predict(X, verbose=0)
        lp = []
        for x in X:
            it.set_tensor(inp["index"], x[None].astype(np.float32))
            it.invoke()
            lp.append(it.get_tensor(outp["index"])[0])
        lp = np.array(lp)
        if np.isnan(lp).any():
            raise SystemExit("TFLite output contains NaN - conversion is broken, do not use this file.")
        info.update(n_checked=int(len(X)), max_abs_diff=float(np.abs(kp - lp).max()),
                    same_top1=float((kp.argmax(1) == lp.argmax(1)).mean()),
                    keras_accuracy=float((kp.argmax(1) == d["y"][te]).mean()),
                    tflite_accuracy=float((lp.argmax(1) == d["y"][te]).mean()))
    info_name = "tflite_info_fp16.json" if a.fp16 else "tflite_info.json"
    with open(os.path.join(a.model_dir, info_name), "w") as fh:
        json.dump(info, fh, indent=2)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
