"""Model definitions (TensorFlow / Keras).

Main model  : 1D-CNN + LSTM ("CNN-LSTM") over MediaPipe landmark sequences.
   - Conv1D layers learn short local motion patterns (a few frames, e.g. a
     hand closing) and hand-shape combinations within each time window.
   - LSTM layers model the order of those patterns over the whole sign.
Baseline    : stacked LSTM only (no CNN) - train it too and compare in Chapter 5
              to justify why the CNN part helps (or doesn't).
"""
from tensorflow import keras
from tensorflow.keras import layers, regularizers

from .config import SEQ_LEN, FEATURE_DIM


def build_cnn_lstm(num_classes: int, seq_len: int = SEQ_LEN, feat: int = FEATURE_DIM,
                   dropout: float = 0.3) -> keras.Model:
    reg = regularizers.l2(1e-4)
    inp = keras.Input(shape=(seq_len, feat), name="landmarks")

    x = layers.Conv1D(64, 3, padding="same", kernel_regularizer=reg)(inp)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv1D(128, 3, padding="same", kernel_regularizer=reg)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling1D(2)(x)                      # 30 -> 15 time steps
    x = layers.Dropout(dropout)(x)
    x = layers.Conv1D(128, 3, padding="same", kernel_regularizer=reg)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    x = layers.LSTM(128, return_sequences=True)(x)
    x = layers.Dropout(dropout)(x)
    x = layers.LSTM(64)(x)

    x = layers.Dense(128, activation="relu", kernel_regularizer=reg)(x)
    x = layers.Dropout(0.4)(x)
    out = layers.Dense(num_classes, activation="softmax", name="probs")(x)
    return keras.Model(inp, out, name="bim_cnn_lstm")


def build_lstm(num_classes: int, seq_len: int = SEQ_LEN, feat: int = FEATURE_DIM,
               dropout: float = 0.3) -> keras.Model:
    inp = keras.Input(shape=(seq_len, feat), name="landmarks")
    x = layers.LSTM(128, return_sequences=True)(inp)
    x = layers.Dropout(dropout)(x)
    x = layers.LSTM(64)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.4)(x)
    out = layers.Dense(num_classes, activation="softmax", name="probs")(x)
    return keras.Model(inp, out, name="bim_lstm")


def build_cnn_lstm_small(num_classes: int, seq_len: int = SEQ_LEN, feat: int = FEATURE_DIM,
                         dropout: float = 0.4) -> keras.Model:
    """About 30% of the parameters of build_cnn_lstm (91k instead of 308k with
    201 features). With only ~575 training clips from 6-7 people, a smaller
    model may memorise individual signers less. Verify with LOSO."""
    reg = regularizers.l2(1e-4)
    inp = keras.Input(shape=(seq_len, feat), name="landmarks")
    x = layers.Dropout(0.1)(inp)                       # input dropout: random landmarks lost
    x = layers.Conv1D(64, 3, padding="same", kernel_regularizer=reg)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv1D(64, 3, padding="same", kernel_regularizer=reg)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling1D(2)(x)
    x = layers.Dropout(dropout)(x)
    x = layers.LSTM(64)(x)
    x = layers.Dropout(dropout)(x)
    x = layers.Dense(64, activation="relu", kernel_regularizer=reg)(x)
    out = layers.Dense(num_classes, activation="softmax", name="probs")(x)
    return keras.Model(inp, out, name="bim_cnn_lstm_small")


ARCHS = {"cnn_lstm": build_cnn_lstm, "lstm": build_lstm, "cnn_lstm_small": build_cnn_lstm_small}
