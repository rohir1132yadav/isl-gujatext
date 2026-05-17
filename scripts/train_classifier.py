"""Train a small MLP on MediaPipe hand-landmark features for ISL fingerspelling.

Reads the CSV produced by extract_landmarks.py:
    label,f0,f1,...,f41
Trains a Keras MLP, evaluates on a held-out test split, and saves:
  - <out>/model.keras           (Keras v3 archive)
  - <out>/labels.json           (class index -> label)
  - <out>/training_report.json  (val/test metrics, per-class accuracy)
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

# Quiet TF startup logging.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import tensorflow as tf
from tensorflow.keras import callbacks, layers, models, regularizers


def build_model(n_features: int, n_classes: int) -> tf.keras.Model:
    inputs = layers.Input(shape=(n_features,), name="landmarks")
    x = layers.Dense(
        256,
        activation="relu",
        kernel_regularizer=regularizers.l2(1e-4),
    )(inputs)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(n_classes, activation="softmax", name="probs")(x)
    model = models.Model(inputs=inputs, outputs=outputs, name="isl_mlp")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    if "label" not in df.columns:
        raise SystemExit("CSV missing 'label' column")
    feature_cols = [c for c in df.columns if c != "label"]
    if len(feature_cols) != 42:
        print(f"WARNING: expected 42 features, got {len(feature_cols)}")

    labels = sorted(df["label"].unique().tolist())
    label_to_idx = {lbl: i for i, lbl in enumerate(labels)}
    y = df["label"].map(label_to_idx).values.astype(np.int64)
    X = df[feature_cols].values.astype(np.float32)

    print(f"Samples: {len(X)}  Features: {X.shape[1]}  Classes: {len(labels)}")
    print(f"Class counts: { {l: int((y == i).sum()) for l, i in label_to_idx.items()} }")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, stratify=y, random_state=args.seed
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.15, stratify=y_train, random_state=args.seed
    )
    print(f"Train: {len(X_train)}  Val: {len(X_val)}  Test: {len(X_test)}")

    tf.random.set_seed(args.seed)
    np.random.seed(args.seed)

    model = build_model(n_features=X.shape[1], n_classes=len(labels))
    model.summary()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    cb = [
        callbacks.EarlyStopping(
            monitor="val_accuracy", patience=12, restore_best_weights=True
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=5, min_lr=1e-5
        ),
    ]

    # Inverse-frequency class weights help the small classes (O, X, M, ...).
    counts = np.bincount(y_train, minlength=len(labels)).astype(np.float32)
    w = counts.sum() / (len(labels) * np.maximum(counts, 1.0))
    class_weight = {i: float(w[i]) for i in range(len(labels))}
    print(f"Class weights (range): {w.min():.2f} .. {w.max():.2f}")

    model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch,
        callbacks=cb,
        class_weight=class_weight,
        verbose=2,
    )

    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"\nTest accuracy: {test_acc:.4f}  loss: {test_loss:.4f}")

    y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
    report = classification_report(
        y_test, y_pred, target_names=labels, output_dict=True, zero_division=0
    )
    print(classification_report(y_test, y_pred, target_names=labels, zero_division=0))

    model.save(out_dir / "model.keras")
    (out_dir / "labels.json").write_text(json.dumps(labels))
    (out_dir / "training_report.json").write_text(
        json.dumps(
            {
                "test_accuracy": float(test_acc),
                "test_loss": float(test_loss),
                "n_samples": int(len(X)),
                "n_classes": int(len(labels)),
                "labels": labels,
                "per_class": report,
            },
            indent=2,
        )
    )
    print(f"\nSaved model + labels to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
