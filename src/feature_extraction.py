"""Speech feature extraction (MFCC, Chroma, Mel Spectrogram, ZCR, Spectral Centroid) and plotting."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from src.config import (
    EXPECTED_TIME_STEPS,
    HOP_LENGTH,
    N_FFT,
    N_MELS,
    N_MFCC,
    SAMPLE_RATE,
    SPECTROGRAMS_DIR,
    WAVEFORMS_DIR,
)

import librosa
import librosa.display
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _align_time_frames(matrix: np.ndarray, target_frames: int = EXPECTED_TIME_STEPS) -> np.ndarray:
    """Pad or truncate the time axis (axis=1) so every sample has identical frame count."""
    current_frames = matrix.shape[1]
    if current_frames == target_frames:
        return matrix
    if current_frames < target_frames:
        pad_width = target_frames - current_frames
        return np.pad(matrix, ((0, 0), (0, pad_width)), mode="constant")
    return matrix[:, :target_frames]


def extract_mfcc_sequence(
    y: np.ndarray,
    sr: int = SAMPLE_RATE,
    n_mfcc: int = N_MFCC,
    n_fft: int = N_FFT,
    hop_length: int = HOP_LENGTH,
) -> np.ndarray:
    """
    Extract MFCC sequence shaped (time_steps, n_mfcc) for LSTM/CNN input.

    Default output shape for 3.0s audio at 22050 Hz: (130, 40).
    """
    mfcc = librosa.feature.mfcc(
        y=y,
        sr=sr,
        n_mfcc=n_mfcc,
        n_fft=n_fft,
        hop_length=hop_length,
    )
    mfcc = _align_time_frames(mfcc, EXPECTED_TIME_STEPS)
    return mfcc.T.astype(np.float32)


def extract_feature_sequence(
    y: np.ndarray,
    sr: int = SAMPLE_RATE,
    n_mfcc: int = N_MFCC,
    n_fft: int = N_FFT,
    hop_length: int = HOP_LENGTH,
) -> np.ndarray:
    """
    Extract rich frame-level acoustic sequence shaped (time_steps, 105):
      - MFCC (40)
      - Delta MFCC (40)
      - Spectral Contrast (7)
      - Chroma STFT (12)
      - RMS Energy (1)
      - Zero Crossing Rate (1)
      - Spectral Centroid (1)
      - Spectral Rolloff (1)
      - Spectral Bandwidth (1)
      - Spectral Flatness (1)
    """
    mfcc = _align_time_frames(
        librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc, n_fft=n_fft, hop_length=hop_length),
        EXPECTED_TIME_STEPS,
    )
    delta_width = min(9, mfcc.shape[1] if mfcc.shape[1] % 2 == 1 else max(3, mfcc.shape[1] - 1))
    mfcc_delta = librosa.feature.delta(mfcc, width=delta_width)

    contrast = _align_time_frames(
        librosa.feature.spectral_contrast(y=y, sr=sr, n_fft=n_fft, hop_length=hop_length),
        EXPECTED_TIME_STEPS,
    )
    chroma = _align_time_frames(
        librosa.feature.chroma_stft(y=y, sr=sr, n_fft=n_fft, hop_length=hop_length),
        EXPECTED_TIME_STEPS,
    )
    rms = _align_time_frames(
        librosa.feature.rms(y=y, frame_length=n_fft, hop_length=hop_length),
        EXPECTED_TIME_STEPS,
    )
    zcr = _align_time_frames(
        librosa.feature.zero_crossing_rate(y=y, frame_length=n_fft, hop_length=hop_length),
        EXPECTED_TIME_STEPS,
    )
    centroid = _align_time_frames(
        librosa.feature.spectral_centroid(y=y, sr=sr, n_fft=n_fft, hop_length=hop_length),
        EXPECTED_TIME_STEPS,
    )
    rolloff = _align_time_frames(
        librosa.feature.spectral_rolloff(y=y, sr=sr, n_fft=n_fft, hop_length=hop_length),
        EXPECTED_TIME_STEPS,
    )
    bandwidth = _align_time_frames(
        librosa.feature.spectral_bandwidth(y=y, sr=sr, n_fft=n_fft, hop_length=hop_length),
        EXPECTED_TIME_STEPS,
    )
    flatness = _align_time_frames(
        librosa.feature.spectral_flatness(y=y, n_fft=n_fft, hop_length=hop_length),
        EXPECTED_TIME_STEPS,
    )

    combined = np.concatenate(
        [mfcc, mfcc_delta, contrast, chroma, rms, zcr, centroid, rolloff, bandwidth, flatness],
        axis=0,
    )
    return combined.T.astype(np.float32)


def extract_all_features(
    y: np.ndarray,
    sr: int = SAMPLE_RATE,
) -> Dict[str, Any]:
    """
    Extract all 5 required acoustic feature families plus summary statistics.

    Extracted features:
      1. MFCC (40 x T) and transposed sequence (T x 40)
      2. Chroma STFT (12 x T)
      3. Mel Spectrogram in dB (128 x T)
      4. Zero Crossing Rate (1 x T)
      5. Spectral Centroid in Hz (1 x T)
    """
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC, n_fft=N_FFT, hop_length=HOP_LENGTH)
    mfcc_aligned = _align_time_frames(mfcc, EXPECTED_TIME_STEPS)

    chroma = librosa.feature.chroma_stft(y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH)
    mel_spec = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS
    )
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
    zcr = librosa.feature.zero_crossing_rate(y=y, frame_length=N_FFT, hop_length=HOP_LENGTH)
    spectral_centroid = librosa.feature.spectral_centroid(
        y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH
    )

    feature_sequence = extract_feature_sequence(y, sr=sr)

    summary = {
        "mfcc_mean": round(float(np.mean(mfcc_aligned)), 3),
        "mfcc_std": round(float(np.std(mfcc_aligned)), 3),
        "chroma_mean": round(float(np.mean(chroma)), 3),
        "zcr_mean": round(float(np.mean(zcr)), 4),
        "spectral_centroid_hz": round(float(np.mean(spectral_centroid)), 1),
        "mel_db_mean": round(float(np.mean(mel_spec_db)), 2),
        "mfcc_shape": list(mfcc_aligned.T.shape),
        "feature_shape": list(feature_sequence.shape),
    }

    return {
        "mfcc_sequence": mfcc_aligned.T.astype(np.float32),
        "feature_sequence": feature_sequence,
        "mfcc_matrix": mfcc_aligned.astype(np.float32),
        "chroma": chroma.astype(np.float32),
        "mel_spectrogram_db": mel_spec_db.astype(np.float32),
        "zcr": zcr.astype(np.float32),
        "spectral_centroid": spectral_centroid.astype(np.float32),
        "summary": summary,
    }


def _style_dark_axes(ax: plt.Axes, title: str, xlabel: str, ylabel: str) -> None:
    """Apply consistent navy-purple dashboard styling to Matplotlib plots."""
    ax.set_facecolor("#0f172a")
    ax.set_title(title, color="#f8fafc", fontsize=11, fontweight="bold", pad=10)
    ax.set_xlabel(xlabel, color="#cbd5e1", fontsize=9.5)
    ax.set_ylabel(ylabel, color="#cbd5e1", fontsize=9.5)
    ax.tick_params(colors="#94a3b8", labelsize=8.5)
    for spine in ax.spines.values():
        spine.set_color("#334155")


def generate_audio_visualizations(
    y_processed: np.ndarray,
    features: Dict[str, Any],
    file_stem: str,
    sr: int = SAMPLE_RATE,
) -> Dict[str, str]:
    """
    Generate Waveform, MFCC, and Mel Spectrogram PNG charts for a speech sample.

    Returns relative filenames (not full server paths) for safe web serving.
    """
    WAVEFORMS_DIR.mkdir(parents=True, exist_ok=True)
    SPECTROGRAMS_DIR.mkdir(parents=True, exist_ok=True)

    waveform_filename = f"{file_stem}_waveform.png"
    mfcc_filename = f"{file_stem}_mfcc.png"
    mel_filename = f"{file_stem}_mel.png"

    # 1. Waveform + Zero Crossing Rate envelope
    fig, ax = plt.subplots(figsize=(9, 3.2), dpi=140, facecolor="#0b1120")
    times = np.linspace(0, len(y_processed) / sr, num=len(y_processed))
    ax.plot(times, y_processed, color="#a855f7", linewidth=0.9, alpha=0.95)
    ax.fill_between(times, y_processed, 0, color="#6366f1", alpha=0.22)
    ax.axhline(0, color="#475569", linewidth=0.7, linestyle="--")
    _style_dark_axes(ax, "Standardized Speech Waveform (3.0s)", "Time (seconds)", "Amplitude")
    ax.set_xlim(0, len(y_processed) / sr)
    ax.set_ylim(-1.08, 1.08)
    ax.grid(color="#1e293b", linestyle=":", linewidth=0.7)
    fig.tight_layout()
    fig.savefig(WAVEFORMS_DIR / waveform_filename, facecolor=fig.get_facecolor())
    plt.close(fig)

    # 2. MFCC Heatmap
    fig, ax = plt.subplots(figsize=(9, 3.4), dpi=140, facecolor="#0b1120")
    img = librosa.display.specshow(
        features["mfcc_matrix"],
        sr=sr,
        hop_length=HOP_LENGTH,
        x_axis="time",
        cmap="magma",
        ax=ax,
    )
    cbar = fig.colorbar(img, ax=ax, format="%+2.0f")
    cbar.ax.yaxis.set_tick_params(color="#cbd5e1", labelcolor="#cbd5e1")
    cbar.outline.set_edgecolor("#334155")
    _style_dark_axes(ax, "MFCC Coefficients (40 Bands)", "Time (seconds)", "MFCC Index")
    fig.tight_layout()
    fig.savefig(SPECTROGRAMS_DIR / mfcc_filename, facecolor=fig.get_facecolor())
    plt.close(fig)

    # 3. Mel Spectrogram
    fig, ax = plt.subplots(figsize=(9, 3.4), dpi=140, facecolor="#0b1120")
    img = librosa.display.specshow(
        features["mel_spectrogram_db"],
        sr=sr,
        hop_length=HOP_LENGTH,
        x_axis="time",
        y_axis="mel",
        cmap="viridis",
        ax=ax,
    )
    cbar = fig.colorbar(img, ax=ax, format="%+2.0f dB")
    cbar.ax.yaxis.set_tick_params(color="#cbd5e1", labelcolor="#cbd5e1")
    cbar.outline.set_edgecolor("#334155")
    _style_dark_axes(ax, "Mel Spectrogram (dB)", "Time (seconds)", "Frequency (Hz)")
    fig.tight_layout()
    fig.savefig(SPECTROGRAMS_DIR / mel_filename, facecolor=fig.get_facecolor())
    plt.close(fig)

    return {
        "waveform": waveform_filename,
        "mfcc": mfcc_filename,
        "mel_spectrogram": mel_filename,
    }
