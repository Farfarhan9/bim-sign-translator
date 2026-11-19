"""STAGE 5 (optional) - Convert the Keras model to TensorFlow Lite.

Not needed for the main architecture (the Flask server runs the .keras model),
but useful if you later move inference onto the phone, and it is a nice
"model size / latency" comparison table for Chapter 5.

Usage:
    python scripts/export_tflite.py --model-dir models [--fp16]
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="models")
    ap.add_argument("--fp16", action="store_true", help="float16 weights (half size)")
    a = ap.parse_args()

    import tensorflow as tf
    from bimcore.config import SEQ_LEN, FEATURE_DIM

    model = tf.keras.models.load_model(os.path.join(a.model_dir, "bim_model.keras"))

    # fixed batch size 1 makes the LSTM convert to the fused TFLite LSTM op
    @tf.function(input_signature=[tf.TensorSpec([1, SEQ_LEN, FEATURE_DIM], tf.float32)])
    def serve(x):
        return model(x, training=False)

    conv = tf.lite.TFLiteConverter.from_concrete_functions([serve.get_concrete_function()], model)
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
    if a.fp16:
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        conv.target_spec.supported_types = [tf.float16]
    try:
        tfl = conv.convert()
    except Exception as e:
        print("Builtin-only conversion failed, retrying with SELECT_TF_OPS:", e)
        conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS,
                                          tf.lite.OpsSet.SELECT_TF_OPS]
        tfl = conv.convert()

    out = os.path.join(a.model_dir, "bim_model.tflite")
    with open(out, "wb") as fh:
        fh.write(tfl)

    # sanity check: tflite output == keras output
    it = tf.lite.Interpreter(model_path=out)
    it.allocate_tensors()
    x = np.random.randn(1, SEQ_LEN, FEATURE_DIM).astype(np.float32)
    it.set_tensor(it.get_input_details()[0]["index"], x)
    it.invoke()
    diff = np.abs(it.get_tensor(it.get_output_details()[0]["index"]) - model.predict(x, verbose=0)).max()
    print(f"Saved {out} ({os.path.getsize(out) / 1e6:.2f} MB), max diff vs keras = {diff:.2e}")


if __name__ == "__main__":
    main()
