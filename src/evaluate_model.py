"""Model evaluation, validation vs. test comparison, confusion matrix, and learning curves."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.config import (
    CNN_MODEL_PATH,
    EVALUATION_DIR,
    EVALUATION_METRICS_PATH,
    LABEL_ENCODER_PATH,
    LSTM_MODEL_PATH,
    SCALER_PATH,
    TRAINING_HISTORY_PATH,
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow import keras


def plot_training_curves(history_data: Dict[str, List[float]], output_path: Path) -> None:
    """Plot Training vs. Validation Accuracy and Loss curves."""
    epochs = range(1, len(history_data.get("accuracy", [])) + 1)
    if not epochs:
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), dpi=140, facecolor="#0b1120")

    # Accuracy subplot
    ax_acc = axes[0]
    ax_acc.set_facecolor("#0f172a")
    ax_acc.plot(epochs, history_data["accuracy"], label="Train Accuracy", color="#818cf8", linewidth=2.2)
    ax_acc.plot(
        epochs, history_data["val_accuracy"], label="Validation Accuracy", color="#22d3ee", linewidth=2.2
    )
    ax_acc.set_title("Training vs. Validation Accuracy", color="#f8fafc", fontweight="bold", pad=10)
    ax_acc.set_xlabel("Epoch", color="#cbd5e1")
    ax_acc.set_ylabel("Accuracy", color="#cbd5e1")
    ax_acc.set_ylim(0, 1.05)
    ax_acc.grid(color="#1e293b", linestyle=":", linewidth=0.8)
    ax_acc.tick_params(colors="#94a3b8")
    ax_acc.legend(facecolor="#1e293b", edgecolor="#334155", labelcolor="#f8fafc")
    for spine in ax_acc.spines.values():
        spine.set_color("#334155")

    # Loss subplot
    ax_loss = axes[1]
    ax_loss.set_facecolor("#0f172a")
    ax_loss.plot(epochs, history_data["loss"], label="Train Loss", color="#c084fc", linewidth=2.2)
    ax_loss.plot(epochs, history_data["val_loss"], label="Validation Loss", color="#f472b6", linewidth=2.2)
    ax_loss.set_title("Training vs. Validation Loss", color="#f8fafc", fontweight="bold", pad=10)
    ax_loss.set_xlabel("Epoch", color="#cbd5e1")
    ax_loss.set_ylabel("Categorical Cross-Entropy Loss", color="#cbd5e1")
    ax_loss.grid(color="#1e293b", linestyle=":", linewidth=0.8)
    ax_loss.tick_params(colors="#94a3b8")
    ax_loss.legend(facecolor="#1e293b", edgecolor="#334155", labelcolor="#f8fafc")
    for spine in ax_loss.spines.values():
        spine.set_color("#334155")

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    output_path: Path,
    title: str = "Test Set Confusion Matrix (Unseen Speakers)",
) -> None:
    """Plot and save a Seaborn confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(8.2, 6.6), dpi=140, facecolor="#0b1120")
    ax.set_facecolor("#0f172a")

    display_names = [c.capitalize() for c in class_names]
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Purples",
        xticklabels=display_names,
        yticklabels=display_names,
        linewidths=0.6,
        linecolor="#1e293b",
        cbar_kws={"shrink": 0.85},
        ax=ax,
    )
    ax.set_title(title, color="#f8fafc", fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Predicted Emotion", color="#cbd5e1", fontsize=10)
    ax.set_ylabel("True Emotion", color="#cbd5e1", fontsize=10)
    ax.tick_params(colors="#e2e8f0", labelsize=9)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    plt.setp(ax.get_yticklabels(), rotation=0)

    cbar = ax.collections[0].colorbar
    if cbar is not None:
        cbar.ax.yaxis.set_tick_params(color="#cbd5e1", labelcolor="#cbd5e1")

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def evaluate_split(
    model: keras.Model,
    X_split: np.ndarray,
    y_split_idx: np.ndarray,
    class_names: List[str],
) -> Dict[str, Any]:
    """Evaluate a Keras model on a specific dataset split and compute detailed metrics."""
    y_split_onehot = keras.utils.to_categorical(y_split_idx, num_classes=len(class_names))
    loss, accuracy = model.evaluate(X_split, y_split_onehot, verbose=0)

    probs = model.predict(X_split, verbose=0)
    y_pred_idx = np.argmax(probs, axis=1)

    labels_range = list(range(len(class_names)))
    report_dict = classification_report(
        y_split_idx,
        y_pred_idx,
        labels=labels_range,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_split_idx, y_pred_idx, labels=labels_range)

    return {
        "loss": round(float(loss), 4),
        "accuracy": round(float(accuracy), 4),
        "macro_precision": round(float(report_dict["macro avg"]["precision"]), 4),
        "macro_recall": round(float(report_dict["macro avg"]["recall"]), 4),
        "macro_f1": round(float(report_dict["macro avg"]["f1-score"]), 4),
        "weighted_f1": round(float(report_dict["weighted avg"]["f1-score"]), 4),
        "num_samples": int(len(y_split_idx)),
        "classification_report": report_dict,
        "confusion_matrix": cm.tolist(),
    }


def evaluate_and_save_reports(
    lstm_model: keras.Model,
    X_val: np.ndarray,
    y_val_idx: np.ndarray,
    X_test: np.ndarray,
    y_test_idx: np.ndarray,
    class_names: List[str],
    lstm_history: Dict[str, List[float]],
    dataset_summary: Dict[str, Any],
    cnn_model: Optional[keras.Model] = None,
    cnn_history: Optional[Dict[str, List[float]]] = None,
) -> Dict[str, Any]:
    """Compute validation & test evaluations, generate plots, and save JSON summary."""
    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)

    val_metrics = evaluate_split(lstm_model, X_val, y_val_idx, class_names)
    test_metrics = evaluate_split(lstm_model, X_test, y_test_idx, class_names)

    plot_training_curves(lstm_history, EVALUATION_DIR / "accuracy_loss_curves.png")
    plot_confusion_matrix(
        np.array(test_metrics["confusion_matrix"]),
        class_names,
        EVALUATION_DIR / "confusion_matrix.png",
        title="LSTM Test Confusion Matrix (Held-Out Speakers)",
    )

    payload: Dict[str, Any] = {
        "primary_model": "LSTM",
        "classes": class_names,
        "dataset_summary": dataset_summary,
        "training_summary": {
            "epochs_completed": len(lstm_history.get("accuracy", [])),
            "final_train_accuracy": round(float(lstm_history["accuracy"][-1]), 4),
            "best_train_accuracy": round(float(max(lstm_history["accuracy"])), 4),
            "final_train_loss": round(float(lstm_history["loss"][-1]), 4),
            "final_val_accuracy": round(float(lstm_history["val_accuracy"][-1]), 4),
            "best_val_accuracy": round(float(max(lstm_history["val_accuracy"])), 4),
            "final_val_loss": round(float(lstm_history["val_loss"][-1]), 4),
            "best_val_loss": round(float(min(lstm_history["val_loss"])), 4),
        },
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
        "history": lstm_history,
        "charts": {
            "learning_curves": "accuracy_loss_curves.png",
            "confusion_matrix": "confusion_matrix.png",
        },
    }

    if cnn_model is not None and cnn_history is not None:
        cnn_val = evaluate_split(cnn_model, X_val, y_val_idx, class_names)
        cnn_test = evaluate_split(cnn_model, X_test, y_test_idx, class_names)
        payload["cnn_comparison"] = {
            "model_name": "1D-CNN",
            "validation_accuracy": cnn_val["accuracy"],
            "validation_loss": cnn_val["loss"],
            "test_accuracy": cnn_test["accuracy"],
            "test_loss": cnn_test["loss"],
            "test_macro_f1": cnn_test["macro_f1"],
            "history": cnn_history,
        }

        # Soft-voting Ensemble (50/50 BiLSTM + 1D-CNN)
        val_probs_ens = 0.5 * (
            lstm_model.predict(X_val, verbose=0) + cnn_model.predict(X_val, verbose=0)
        )
        test_probs_ens = 0.5 * (
            lstm_model.predict(X_test, verbose=0) + cnn_model.predict(X_test, verbose=0)
        )
        val_pred_ens = np.argmax(val_probs_ens, axis=1)
        test_pred_ens = np.argmax(test_probs_ens, axis=1)
        labels_range = list(range(len(class_names)))
        ens_val_report = classification_report(
            y_val_idx, val_pred_ens, labels=labels_range, target_names=class_names, output_dict=True, zero_division=0
        )
        ens_test_report = classification_report(
            y_test_idx, test_pred_ens, labels=labels_range, target_names=class_names, output_dict=True, zero_division=0
        )
        ens_cm = confusion_matrix(y_test_idx, test_pred_ens, labels=labels_range)
        plot_confusion_matrix(
            ens_cm,
            class_names,
            EVALUATION_DIR / "confusion_matrix.png",
            title="Ensemble (BiLSTM + 1D-CNN) Test Confusion Matrix (Held-Out Speakers)",
        )
        payload["ensemble_comparison"] = {
            "model_name": "Ensemble (BiLSTM + 1D-CNN)",
            "validation_accuracy": round(float(ens_val_report["accuracy"]), 4),
            "validation_macro_f1": round(float(ens_val_report["macro avg"]["f1-score"]), 4),
            "test_accuracy": round(float(ens_test_report["accuracy"]), 4),
            "test_macro_f1": round(float(ens_test_report["macro avg"]["f1-score"]), 4),
            "classification_report": ens_test_report,
            "confusion_matrix": ens_cm.tolist(),
        }

    with open(EVALUATION_METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    return payload


if __name__ == "__main__":
    # Standalone re-evaluation using saved artifacts and dataset manifest
    from src.dataset_loader import prepare_dataset_features

    if not (LSTM_MODEL_PATH.exists() and LABEL_ENCODER_PATH.exists() and SCALER_PATH.exists()):
        raise FileNotFoundError(
            "Trained model artifacts not found. Run `python -m src.train_model` first."
        )

    X, y_str, splits, manifest_df = prepare_dataset_features(save_manifest=False)
    with open(LABEL_ENCODER_PATH, "rb") as f:
        le = pickle.load(f)
    with open(SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)

    n_samples, t_steps, n_feats = X.shape
    X_scaled = scaler.transform(X.reshape(-1, n_feats)).reshape(n_samples, t_steps, n_feats)
    y_idx = le.transform(y_str)

    val_mask = splits == "val"
    test_mask = splits == "test"

    lstm_model = keras.models.load_model(LSTM_MODEL_PATH)
    history_data: Dict[str, List[float]] = {}
    if TRAINING_HISTORY_PATH.exists():
        with open(TRAINING_HISTORY_PATH, "r", encoding="utf-8") as f:
            history_data = json.load(f).get("lstm", {})

    cnn_model = keras.models.load_model(CNN_MODEL_PATH) if CNN_MODEL_PATH.exists() else None
    cnn_hist = None
    if TRAINING_HISTORY_PATH.exists():
        with open(TRAINING_HISTORY_PATH, "r", encoding="utf-8") as f:
            cnn_hist = json.load(f).get("cnn")

    dataset_summary = {
        "total_samples": int(len(manifest_df)),
        "train_samples": int((splits == "train").sum()),
        "val_samples": int(val_mask.sum()),
        "test_samples": int(test_mask.sum()),
        "datasets_used": sorted(manifest_df["dataset"].unique().tolist()),
        "unique_speakers": int(manifest_df["speaker_id"].nunique()),
    }

    report = evaluate_and_save_reports(
        lstm_model=lstm_model,
        X_val=X_scaled[val_mask],
        y_val_idx=y_idx[val_mask],
        X_test=X_scaled[test_mask],
        y_test_idx=y_idx[test_mask],
        class_names=list(le.classes_),
        lstm_history=history_data,
        dataset_summary=dataset_summary,
        cnn_model=cnn_model,
        cnn_history=cnn_hist,
    )
    print(f"Validation Accuracy: {report['validation_metrics']['accuracy']:.4f}")
    print(f"Test Accuracy:       {report['test_metrics']['accuracy']:.4f}")
    print(f"Saved evaluation metrics to {EVALUATION_METRICS_PATH}")
