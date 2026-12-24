"""Inference module loading the trained Keras model, LabelEncoder, and Feature Scaler."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.config import (
    CNN_MODEL_PATH,
    EMOTION_METADATA,
    LABEL_ENCODER_PATH,
    LSTM_MODEL_PATH,
    SCALER_PATH,
)
from tensorflow import keras
from src.feature_extraction import (
    extract_all_features,
    extract_feature_sequence,
    extract_mfcc_sequence,
    generate_audio_visualizations,
)
from src.preprocessing import preprocess_audio_for_windows

_MODEL_CACHE: Dict[str, Any] = {}


def is_model_ready() -> Tuple[bool, str]:
    """Verify whether the trained model, encoder, and scaler exist on disk."""
    missing = []
    if not LSTM_MODEL_PATH.exists():
        missing.append("emotion_model.keras")
    if not LABEL_ENCODER_PATH.exists():
        missing.append("label_encoder.pkl")
    if not SCALER_PATH.exists():
        missing.append("feature_scaler.pkl")

    if missing:
        return (
            False,
            "Trained model artifacts are missing ("
            + ", ".join(missing)
            + "). Download a supported dataset (RAVDESS, TESS, or EMO-DB) and run "
            "`python -m src.train_model` to train the model.",
        )
    return True, "Model ready"


def _load_single_model(model_path: Path) -> Tuple[keras.Model, Any, Any]:
    """Load and cache a single Keras model along with LabelEncoder and StandardScaler."""
    cache_key = str(model_path)
    mtime = model_path.stat().st_mtime

    if cache_key not in _MODEL_CACHE or _MODEL_CACHE[cache_key]["mtime"] != mtime:
        model = keras.models.load_model(model_path)
        with open(LABEL_ENCODER_PATH, "rb") as f:
            label_encoder = pickle.load(f)
        with open(SCALER_PATH, "rb") as f:
            scaler = pickle.load(f)
        _MODEL_CACHE[cache_key] = {
            "mtime": mtime,
            "model": model,
            "label_encoder": label_encoder,
            "scaler": scaler,
        }

    entry = _MODEL_CACHE[cache_key]
    return entry["model"], entry["label_encoder"], entry["scaler"]


def _load_artifacts(model_type: str = "ensemble") -> Tuple[List[keras.Model], Any, Any, str]:
    """Load model(s), LabelEncoder, and StandardScaler for ensemble, BiLSTM, or 1D-CNN inference."""
    ready, message = is_model_ready()
    if not ready:
        raise FileNotFoundError(message)

    normalized = (model_type or "ensemble").strip().lower()
    if normalized == "ensemble" and CNN_MODEL_PATH.exists():
        lstm_m, le, scaler = _load_single_model(LSTM_MODEL_PATH)
        cnn_m, _, _ = _load_single_model(CNN_MODEL_PATH)
        return [lstm_m, cnn_m], le, scaler, "Ensemble (BiLSTM + 1D-CNN)"
    if normalized == "cnn" and CNN_MODEL_PATH.exists():
        cnn_m, le, scaler = _load_single_model(CNN_MODEL_PATH)
        return [cnn_m], le, scaler, "1D-CNN"

    lstm_m, le, scaler = _load_single_model(LSTM_MODEL_PATH)
    return [lstm_m], le, scaler, "BiLSTM"


def predict_emotion(
    audio_path: str | Path,
    file_stem: str,
    model_type: str = "ensemble",
) -> Dict[str, Any]:
    """
    Run end-to-end preprocessing, multi-window feature extraction, and neural emotion prediction.

    All predictions and probabilities come directly from the trained Keras model(s).
    """
    models, label_encoder, scaler, model_label = _load_artifacts(model_type=model_type)

    # Identical preprocessing pipeline as training, plus overlapping windows across the full clip
    _, y_processed, windows, weights, audio_meta = preprocess_audio_for_windows(
        audio_path,
        apply_noise_reduction=True,
        validate_duration=True,
    )

    expected_feats = int(getattr(scaler, "n_features_in_", 40))
    window_seqs: List[np.ndarray] = []
    for win in windows:
        if expected_feats == 40:
            seq = extract_mfcc_sequence(win)
        else:
            seq = extract_feature_sequence(win)
        window_seqs.append(seq)

    X_batch = np.stack(window_seqs, axis=0)  # (num_windows, time_steps, n_feats)
    n_win, t_steps, n_feats = X_batch.shape
    X_scaled = scaler.transform(X_batch.reshape(-1, n_feats)).reshape(n_win, t_steps, n_feats)

    # Soft-vote average across models, then speech-activity weighted average across windows
    model_window_probs = np.mean(
        [m.predict(X_scaled, verbose=0) for m in models],
        axis=0,
    )  # (num_windows, num_classes)

    # Gentle sqrt(RMS) weighting so active phrases count equally without one spike dominating
    w_arr = np.sqrt(np.maximum(np.asarray(weights, dtype=np.float64), 1e-6))
    w_arr = w_arr / np.sum(w_arr)
    probabilities = np.sum(model_window_probs * w_arr[:, None], axis=0)
    probabilities = probabilities / np.maximum(np.sum(probabilities), 1e-12)

    features = extract_all_features(y_processed)
    class_names = list(label_encoder.classes_)

    top_idx = int(np.argmax(probabilities))
    predicted_key = str(class_names[top_idx]).lower()
    confidence_pct = round(float(probabilities[top_idx]) * 100.0, 2)

    emotion_scores: List[Dict[str, Any]] = []
    for idx, cls_name in enumerate(class_names):
        key = str(cls_name).lower()
        meta = EMOTION_METADATA.get(
            key,
            {
                "label": key.capitalize(),
                "color": "#818cf8",
                "accent": "rgba(129, 140, 248, 0.2)",
                "icon": "bi-soundwave",
                "emoji": "🎙️",
                "description": "Detected vocal emotion class.",
            },
        )
        emotion_scores.append(
            {
                "key": key,
                "label": meta["label"],
                "probability": round(float(probabilities[idx]) * 100.0, 2),
                "color": meta["color"],
                "accent": meta["accent"],
                "icon": meta["icon"],
                "emoji": meta["emoji"],
                "description": meta["description"],
            }
        )

    emotion_scores.sort(key=lambda item: item["probability"], reverse=True)
    primary_meta = emotion_scores[0]

    visualizations = generate_audio_visualizations(
        y_processed=y_processed,
        features=features,
        file_stem=file_stem,
    )

    return {
        "model_used": model_label,
        "predicted_emotion": primary_meta["label"],
        "predicted_key": predicted_key,
        "confidence": confidence_pct,
        "primary_meta": primary_meta,
        "probabilities": emotion_scores,
        "audio_metadata": audio_meta,
        "feature_summary": features["summary"],
        "visualizations": visualizations,
    }
