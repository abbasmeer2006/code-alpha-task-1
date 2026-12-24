"""Train LSTM (primary) and 1D-CNN (comparison) Speech Emotion Recognition models."""

from __future__ import annotations

import argparse
import json
import pickle
from typing import Dict, Tuple

import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight

from src.config import (
    CNN_MODEL_PATH,
    EVALUATION_DIR,
    LABEL_ENCODER_PATH,
    LSTM_MODEL_PATH,
    MODELS_DIR,
    SCALER_PATH,
    TRAINING_HISTORY_PATH,
    ensure_directories,
)
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from src.dataset_loader import prepare_dataset_features
from src.evaluate_model import evaluate_and_save_reports


def set_reproducibility_seed(seed: int = 42) -> None:
    """Fix NumPy and TensorFlow random seeds for reproducible experiments."""
    np.random.seed(seed)
    tf.random.set_seed(seed)


def build_lstm_model(input_shape: Tuple[int, int], num_classes: int) -> keras.Model:
    """Build the primary regularized Bidirectional LSTM speech emotion classifier."""
    reg = keras.regularizers.l2(1e-4)
    inputs = keras.Input(shape=input_shape, name="acoustic_input")
    x = layers.SpatialDropout1D(0.15, name="spatial_drop_1")(inputs)
    x = layers.Conv1D(96, kernel_size=3, padding="same", activation="relu", kernel_regularizer=reg, name="stem_conv")(x)
    x = layers.BatchNormalization(name="stem_bn")(x)

    x = layers.Bidirectional(
        layers.LSTM(96, return_sequences=True, dropout=0.25, recurrent_dropout=0.0, kernel_regularizer=reg),
        name="bilstm_1",
    )(x)
    x = layers.BatchNormalization(name="bn_1")(x)
    x = layers.Dropout(0.35, name="dropout_1")(x)

    x = layers.Bidirectional(
        layers.LSTM(64, return_sequences=True, dropout=0.25, recurrent_dropout=0.0, kernel_regularizer=reg),
        name="bilstm_2",
    )(x)
    x = layers.BatchNormalization(name="bn_2")(x)

    avg_pool = layers.GlobalAveragePooling1D(name="lstm_gap")(x)
    max_pool = layers.GlobalMaxPooling1D(name="lstm_gmp")(x)
    x = layers.Concatenate(name="lstm_pool_concat")([avg_pool, max_pool])
    x = layers.Dropout(0.40, name="dropout_2")(x)

    x = layers.Dense(96, activation="relu", kernel_regularizer=reg, name="dense_1")(x)
    x = layers.BatchNormalization(name="bn_3")(x)
    x = layers.Dropout(0.35, name="dropout_3")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="emotion_output")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="SER_BiLSTM")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=8e-4),
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
        metrics=["accuracy"],
    )
    return model


def build_cnn_model(input_shape: Tuple[int, int], num_classes: int) -> keras.Model:
    """Build a regularized multi-scale 1D-CNN model for architectural comparison and ensembling."""
    reg = keras.regularizers.l2(1e-4)
    inputs = keras.Input(shape=input_shape, name="acoustic_input")
    x = layers.SpatialDropout1D(0.15, name="cnn_spatial_drop")(inputs)

    x = layers.Conv1D(96, kernel_size=5, padding="same", activation="relu", kernel_regularizer=reg, name="conv_1")(x)
    x = layers.BatchNormalization(name="cnn_bn_1")(x)
    x = layers.MaxPooling1D(pool_size=2, name="pool_1")(x)
    x = layers.Dropout(0.30, name="cnn_drop_1")(x)

    x = layers.Conv1D(160, kernel_size=5, padding="same", activation="relu", kernel_regularizer=reg, name="conv_2")(x)
    x = layers.BatchNormalization(name="cnn_bn_2")(x)
    x = layers.MaxPooling1D(pool_size=2, name="pool_2")(x)
    x = layers.Dropout(0.30, name="cnn_drop_2")(x)

    x = layers.Conv1D(256, kernel_size=3, padding="same", activation="relu", kernel_regularizer=reg, name="conv_3")(x)
    x = layers.BatchNormalization(name="cnn_bn_3")(x)

    avg_pool = layers.GlobalAveragePooling1D(name="cnn_gap")(x)
    max_pool = layers.GlobalMaxPooling1D(name="cnn_gmp")(x)
    x = layers.Concatenate(name="cnn_pool_concat")([avg_pool, max_pool])
    x = layers.Dropout(0.40, name="cnn_drop_3")(x)

    x = layers.Dense(96, activation="relu", kernel_regularizer=reg, name="cnn_dense_1")(x)
    x = layers.BatchNormalization(name="cnn_bn_4")(x)
    x = layers.Dropout(0.35, name="cnn_drop_4")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="emotion_output")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="SER_1D_CNN")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=8e-4),
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
        metrics=["accuracy"],
    )
    return model


def augment_training_mfcc(
    X_train: np.ndarray,
    y_train_idx: np.ndarray,
    seed: int = 42,
    copies: int = 2,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create augmented training copies (Gaussian jitter + SpecAugment masking + time shift)
    strictly on the training split to improve generalization across unseen speakers.
    """
    rng = np.random.default_rng(seed)
    X_parts = [X_train]
    y_parts = [y_train_idx]

    for copy_idx in range(copies):
        X_aug = X_train.copy()
        noise_std = 0.08 if copy_idx == 0 else 0.14
        X_aug += rng.normal(0.0, noise_std, size=X_aug.shape).astype(np.float32)

        n_samples, t_steps, n_feats = X_aug.shape
        for i in range(n_samples):
            # Random small circular time shift (±8 frames ~ ±0.18s)
            shift = int(rng.integers(-8, 9))
            if shift != 0:
                X_aug[i] = np.roll(X_aug[i], shift=shift, axis=0)

            # Light SpecAugment-style time & feature masking
            t_width = int(rng.integers(4, 16))
            t_start = int(rng.integers(0, max(1, t_steps - t_width)))
            X_aug[i, t_start : t_start + t_width, :] = 0.0

            f_max = max(3, min(12, n_feats // 8))
            f_width = int(rng.integers(2, f_max))
            f_start = int(rng.integers(0, max(1, n_feats - f_width)))
            X_aug[i, :, f_start : f_start + f_width] = 0.0

        X_parts.append(X_aug)
        y_parts.append(y_train_idx)

    X_combined = np.concatenate(X_parts, axis=0)
    y_combined = np.concatenate(y_parts, axis=0)

    perm = rng.permutation(len(X_combined))
    return X_combined[perm], y_combined[perm]


def _convert_history(history: keras.callbacks.History) -> Dict[str, list]:
    return {k: [float(v) for v in vals] for k, vals in history.history.items()}


def train_pipeline(
    epochs: int = 50,
    batch_size: int = 32,
    train_cnn: bool = True,
    augment_train: bool = True,
) -> Dict[str, object]:
    """End-to-end data preparation, model training, saving, and evaluation."""
    ensure_directories()
    set_reproducibility_seed(42)

    X, y_str, splits, manifest_df = prepare_dataset_features(apply_noise_reduction=True)

    train_mask = splits == "train"
    val_mask = splits == "val"
    test_mask = splits == "test"

    label_encoder = LabelEncoder()
    y_idx = label_encoder.fit_transform(y_str)
    class_names = list(label_encoder.classes_)
    num_classes = len(class_names)

    # Fit StandardScaler ONLY on training split to prevent feature leakage
    n_samples, t_steps, n_feats = X.shape
    scaler = StandardScaler()
    X_train_flat = X[train_mask].reshape(-1, n_feats)
    scaler.fit(X_train_flat)

    X_train = scaler.transform(X[train_mask].reshape(-1, n_feats)).reshape(-1, t_steps, n_feats)
    X_val = scaler.transform(X[val_mask].reshape(-1, n_feats)).reshape(-1, t_steps, n_feats)
    X_test = scaler.transform(X[test_mask].reshape(-1, n_feats)).reshape(-1, t_steps, n_feats)

    y_train_idx = y_idx[train_mask]
    y_val_idx = y_idx[val_mask]
    y_test_idx = y_idx[test_mask]

    if augment_train:
        X_train_fit, y_train_fit_idx = augment_training_mfcc(X_train, y_train_idx)
    else:
        X_train_fit, y_train_fit_idx = X_train, y_train_idx

    y_train_cat = keras.utils.to_categorical(y_train_fit_idx, num_classes=num_classes)
    y_val_cat = keras.utils.to_categorical(y_val_idx, num_classes=num_classes)

    classes_present = np.unique(y_train_fit_idx)
    weights = compute_class_weight("balanced", classes=classes_present, y=y_train_fit_idx)
    class_weight = {int(cls): float(w) for cls, w in zip(classes_present, weights)}

    # Save preprocessing artifacts
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    with open(LABEL_ENCODER_PATH, "wb") as f:
        pickle.dump(label_encoder, f)
    with open(SCALER_PATH, "wb") as f:
        pickle.dump(scaler, f)

    input_shape = (t_steps, n_feats)

    # 1. Train Primary BiLSTM Model
    print("\n--- Training Primary BiLSTM Model ---")
    lstm_model = build_lstm_model(input_shape, num_classes)
    lstm_model.summary()

    lstm_callbacks = [
        keras.callbacks.ModelCheckpoint(
            filepath=str(LSTM_MODEL_PATH),
            monitor="val_loss",
            mode="min",
            save_best_only=True,
            verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=12,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,
            min_lr=1e-5,
            verbose=1,
        ),
    ]

    lstm_hist_obj = lstm_model.fit(
        X_train_fit,
        y_train_cat,
        validation_data=(X_val, y_val_cat),
        epochs=epochs,
        batch_size=batch_size,
        class_weight=class_weight,
        callbacks=lstm_callbacks,
        verbose=1,
    )
    lstm_history = _convert_history(lstm_hist_obj)
    # Load best checkpointed LSTM weights for final evaluation
    if LSTM_MODEL_PATH.exists():
        lstm_model = keras.models.load_model(LSTM_MODEL_PATH)

    cnn_model = None
    cnn_history = None
    if train_cnn:
        print("\n--- Training Comparison 1D-CNN Model ---")
        cnn_model = build_cnn_model(input_shape, num_classes)
        cnn_callbacks = [
            keras.callbacks.ModelCheckpoint(
                filepath=str(CNN_MODEL_PATH),
                monitor="val_loss",
                mode="min",
                save_best_only=True,
                verbose=1,
            ),
            keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=12,
                restore_best_weights=True,
                verbose=1,
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=5,
                min_lr=1e-5,
                verbose=1,
            ),
        ]
        cnn_hist_obj = cnn_model.fit(
            X_train_fit,
            y_train_cat,
            validation_data=(X_val, y_val_cat),
            epochs=epochs,
            batch_size=batch_size,
            class_weight=class_weight,
            callbacks=cnn_callbacks,
            verbose=1,
        )
        cnn_history = _convert_history(cnn_hist_obj)
        if CNN_MODEL_PATH.exists():
            cnn_model = keras.models.load_model(CNN_MODEL_PATH)

    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    with open(TRAINING_HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump({"lstm": lstm_history, "cnn": cnn_history}, f, indent=2)

    dataset_summary = {
        "total_samples": int(len(manifest_df)),
        "train_samples": int(train_mask.sum()),
        "val_samples": int(val_mask.sum()),
        "test_samples": int(test_mask.sum()),
        "datasets_used": sorted(manifest_df["dataset"].unique().tolist()),
        "unique_speakers": int(manifest_df["speaker_id"].nunique()),
        "speaker_disjoint": bool(manifest_df["speaker_id"].nunique() >= 3),
        "emotion_counts": {k: int(v) for k, v in manifest_df["emotion"].value_counts().items()},
    }

    report = evaluate_and_save_reports(
        lstm_model=lstm_model,
        X_val=X_val,
        y_val_idx=y_val_idx,
        X_test=X_test,
        y_test_idx=y_test_idx,
        class_names=class_names,
        lstm_history=lstm_history,
        dataset_summary=dataset_summary,
        cnn_model=cnn_model,
        cnn_history=cnn_history,
    )

    print("\n=== Training & Evaluation Complete ===")
    print(f"BiLSTM   Validation Accuracy: {report['validation_metrics']['accuracy']:.4f}")
    print(f"BiLSTM   Test Accuracy:       {report['test_metrics']['accuracy']:.4f}")
    if "cnn_comparison" in report:
        print(f"1D-CNN   Validation Accuracy: {report['cnn_comparison']['validation_accuracy']:.4f}")
        print(f"1D-CNN   Test Accuracy:       {report['cnn_comparison']['test_accuracy']:.4f}")
    if "ensemble_comparison" in report:
        print(f"Ensemble Validation Accuracy: {report['ensemble_comparison']['validation_accuracy']:.4f}")
        print(f"Ensemble Test Accuracy:       {report['ensemble_comparison']['test_accuracy']:.4f}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train SER LSTM & CNN models")
    parser.add_argument("--epochs", type=int, default=50, help="Maximum training epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--no-cnn", action="store_true", help="Skip optional 1D-CNN comparison model")
    parser.add_argument("--no-augment", action="store_true", help="Disable training MFCC augmentation")
    args = parser.parse_args()

    train_pipeline(
        epochs=args.epochs,
        batch_size=args.batch_size,
        train_cnn=not args.no_cnn,
        augment_train=not args.no_augment,
    )
