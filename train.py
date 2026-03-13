"""
AirGuard-EdgeML autoresearch train.py
THIS FILE IS EDITED BY THE AGENT.
Contains model architecture, hyperparameters, and training logic.
Single optimization target: val_f1_macro (higher is better).
Fixed time budget: TIME_BUDGET seconds (from prepare.py).
Windows-compatible (Python 3.11, TensorFlow 2.20.0)
"""

import os
import time
import numpy as np

# Suppress TF info/warning logs on Windows
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from prepare import TIME_BUDGET, prepare_dataset, evaluate_f1

# ---------------------------------------------------------------------------
# Hyperparameters — agent edits everything in this section
# ---------------------------------------------------------------------------

# Features to use — available: 'temperature', 'humidity', 'pm25', 'pm10', 'co2', 'voc'
FEATURE_COLS = ['temperature', 'humidity', 'pm25']

# Sliding window size (rows of history per sample, ~1 row per second)
WINDOW_SIZE = 10

# Optimizer
LEARNING_RATE = 5e-4
BATCH_SIZE    = 512

# Regularization
DROPOUT_RATE   = 0.0    # 0.0 = disabled
USE_BATCH_NORM = False

# Layer sizes — list of units per Dense hidden layer
HIDDEN_LAYERS = [32, 16, 8]

# Handle class imbalance
USE_CLASS_WEIGHTS = True

# ---------------------------------------------------------------------------
# Model definition — agent can restructure this freely
# ---------------------------------------------------------------------------

def soft_f1_loss(y_true, y_pred):
    """Macro soft-F1 loss — averages soft F1 over both classes.
    Directly optimizes the evaluation metric instead of BCE.
    Best result: val_f1_macro = 0.937911
    """
    y_true = tf.cast(y_true, tf.float32)

    # Positive class F1
    tp_pos = tf.reduce_sum(y_true * y_pred)
    fp_pos = tf.reduce_sum((1 - y_true) * y_pred)
    fn_pos = tf.reduce_sum(y_true * (1 - y_pred))
    f1_pos = (2 * tp_pos) / (2 * tp_pos + fp_pos + fn_pos + 1e-8)

    # Negative class F1 (flip labels and preds)
    y_true_neg = 1 - y_true
    y_pred_neg = 1 - y_pred
    tp_neg = tf.reduce_sum(y_true_neg * y_pred_neg)
    fp_neg = tf.reduce_sum((1 - y_true_neg) * y_pred_neg)
    fn_neg = tf.reduce_sum(y_true_neg * (1 - y_pred_neg))
    f1_neg = (2 * tp_neg) / (2 * tp_neg + fp_neg + fn_neg + 1e-8)

    macro_f1 = (f1_pos + f1_neg) / 2
    return 1 - macro_f1


def build_model(input_dim):
    inputs = keras.Input(shape=(input_dim,))
    x = inputs

    for units in HIDDEN_LAYERS:
        x = layers.Dense(units)(x)
        if USE_BATCH_NORM:
            x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        if DROPOUT_RATE > 0.0:
            x = layers.Dropout(DROPOUT_RATE)(x)

    outputs = layers.Dense(1, activation='sigmoid')(x)
    model = keras.Model(inputs, outputs)

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss=soft_f1_loss,
        metrics=['accuracy']
    )
    return model


# ---------------------------------------------------------------------------
# Training — agent can modify training strategy but not the eval call
# ---------------------------------------------------------------------------

def main():
    t_start = time.time()

    # Load and prepare data
    X_train, X_val, y_train, y_val, scaler, input_dim = prepare_dataset(
        FEATURE_COLS, WINDOW_SIZE
    )

    y_train = y_train.astype(np.float32)
    y_val = y_val.astype(np.float32)

    print(f"Input dim   : {input_dim}")
    print(f"Train size  : {len(X_train):,}")
    print(f"Val size    : {len(X_val):,}")
    print(f"Label balance (val): {y_val.mean():.3f} positive")

    # Class weights
    if USE_CLASS_WEIGHTS:
        n_neg   = int((y_train == 0).sum())
        n_pos   = int((y_train == 1).sum())
        total   = n_neg + n_pos
        if n_neg == 0 or n_pos == 0:
            class_weight = None
            print(
                "Skipping class weights because one class is missing "
                f"(n_neg={n_neg}, n_pos={n_pos})."
            )
        else:
            class_weight = {0: total / (2 * n_neg), 1: total / (2 * n_pos)}
            print(f"Class weights: {class_weight}")
    else:
        class_weight = None

    # Build model
    model = build_model(input_dim)
    model.summary()

    # Time-budget-aware callbacks
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=5,
            restore_best_weights=True,
            verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=3,
            min_lr=1e-6,
            verbose=1
        )
    ]

    # Convert class_weight dict to sample_weight array instead
    if USE_CLASS_WEIGHTS and class_weight is not None:
        sample_weight = np.where(y_train == 1, class_weight[1], class_weight[0])
    else:
        sample_weight = None

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=100,
        batch_size=BATCH_SIZE,
        sample_weight=sample_weight,
        callbacks=callbacks,
        verbose=1
    )
    # ---------------------------------------------------------------------------
    # Evaluation — DO NOT modify below this line
    # ---------------------------------------------------------------------------
    val_f1_macro = evaluate_f1(model, X_val, y_val)
    t_end = time.time()

    print("\n" + "=" * 50)
    print(f"val_f1_macro    : {val_f1_macro:.6f}")
    print(f"training_seconds: {t_end - t_start:.1f}")
    print(f"input_dim       : {input_dim}")
    print(f"window_size     : {WINDOW_SIZE}")
    print(f"features        : {FEATURE_COLS}")
    print(f"hidden_layers   : {HIDDEN_LAYERS}")
    print(f"learning_rate   : {LEARNING_RATE}")
    print(f"batch_size      : {BATCH_SIZE}")
    print(f"dropout         : {DROPOUT_RATE}")
    print(f"batch_norm      : {USE_BATCH_NORM}")
    print(f"class_weights   : {USE_CLASS_WEIGHTS}")
    print("=" * 50)

    return val_f1_macro


if __name__ == "__main__":
    main()