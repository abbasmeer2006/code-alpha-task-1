"""Audio loading, validation, cleaning, and standardization using Librosa."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import librosa
import noisereduce as nr
import numpy as np

from src.config import (
    MAX_AUDIO_DURATION,
    MIN_AUDIO_DURATION,
    SAMPLE_RATE,
    TARGET_DURATION,
    TARGET_SAMPLES,
    TRIM_TOP_DB,
)


class AudioValidationError(ValueError):
    """Raised when an audio file is unreadable, corrupted, silent, or invalid."""


def load_raw_audio(
    file_path: str | Path,
    sr: int = SAMPLE_RATE,
    validate_duration: bool = True,
) -> Tuple[np.ndarray, int, float]:
    """Load an audio file as a mono float32 waveform and validate basic properties."""
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise AudioValidationError("Uploaded audio file could not be found.")
    if path.stat().st_size == 0:
        raise AudioValidationError("The uploaded audio file is empty (0 bytes).")

    try:
        y, loaded_sr = librosa.load(str(path), sr=sr, mono=True)
    except Exception as exc:  # noqa: BLE001 - wrap decoder errors cleanly
        raise AudioValidationError(
            "Unable to decode audio file. Please upload a valid WAV, MP3, OGG, FLAC, or M4A file."
        ) from exc

    if y is None or len(y) == 0:
        raise AudioValidationError("Audio file contains no readable samples.")

    if not np.all(np.isfinite(y)):
        raise AudioValidationError("Audio file contains invalid non-finite sample values.")

    duration = float(len(y) / loaded_sr)
    if validate_duration:
        if duration < MIN_AUDIO_DURATION:
            raise AudioValidationError(
                f"Audio is too short ({duration:.2f}s). Minimum supported duration is {MIN_AUDIO_DURATION:.1f}s."
            )
        if duration > MAX_AUDIO_DURATION:
            raise AudioValidationError(
                f"Audio is too long ({duration:.1f}s). Maximum supported duration is {MAX_AUDIO_DURATION:.0f}s."
            )

    if float(np.max(np.abs(y))) < 1e-6:
        raise AudioValidationError("Audio contains only silence. Please provide speech audio.")

    return y.astype(np.float32), int(loaded_sr), duration


def reduce_noise(y: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Apply gentle stationary noise reduction while preserving vocal transients."""
    if len(y) < int(sr * 0.25):
        return y
    try:
        cleaned = nr.reduce_noise(
            y=y,
            sr=sr,
            stationary=True,
            prop_decrease=0.60,
        )
        if np.all(np.isfinite(cleaned)) and float(np.max(np.abs(cleaned))) > 1e-6:
            return cleaned.astype(np.float32)
    except Exception:  # noqa: BLE001 - fall back safely on edge-case inputs
        pass
    return y


def trim_silence(y: np.ndarray, sr: int = SAMPLE_RATE, top_db: int = TRIM_TOP_DB) -> np.ndarray:
    """Trim leading and trailing silence without discarding short utterances."""
    trimmed, _ = librosa.effects.trim(y, top_db=top_db)
    if len(trimmed) < int(sr * 0.15):
        return y
    return trimmed.astype(np.float32)


def normalize_audio(y: np.ndarray) -> np.ndarray:
    """Peak-normalize waveform amplitude to [-1.0, 1.0]."""
    peak = float(np.max(np.abs(y)))
    if peak < 1e-6:
        return y
    return (y / peak).astype(np.float32)


def standardize_duration(
    y: np.ndarray,
    sr: int = SAMPLE_RATE,
    target_duration: float = TARGET_DURATION,
) -> np.ndarray:
    """Pad or crop audio to an exact fixed length centered on highest vocal energy."""
    target_len = int(sr * target_duration)
    current_len = len(y)

    if current_len == target_len:
        return y.astype(np.float32)

    if current_len < target_len:
        pad_total = target_len - current_len
        pad_left = pad_total // 2
        pad_right = pad_total - pad_left
        return np.pad(y, (pad_left, pad_right), mode="constant").astype(np.float32)

    # For longer clips, select the window with the highest RMS energy
    frame_len = min(2048, target_len)
    rms = librosa.feature.rms(y=y, frame_length=frame_len, hop_length=512)[0]
    peak_sample = int(np.argmax(rms) * 512)
    start = max(0, peak_sample - target_len // 2)
    if start + target_len > current_len:
        start = current_len - target_len
    return y[start : start + target_len].astype(np.float32)


def extract_overlapping_windows(
    y: np.ndarray,
    sr: int = SAMPLE_RATE,
    target_duration: float = TARGET_DURATION,
    hop_duration: float = 1.5,
    max_windows: int = 12,
) -> Tuple[List[np.ndarray], List[float]]:
    """
    Split a trimmed waveform into overlapping fixed-duration windows for inference.

    Returns:
        windows: List of normalized float32 waveforms of exact target_len.
        weights: Relative speech-activity weights (pre-normalization RMS) per window.
    """
    target_len = int(sr * target_duration)
    hop_len = max(1, int(sr * hop_duration))
    current_len = len(y)

    if current_len <= target_len:
        win = standardize_duration(normalize_audio(y), sr=sr, target_duration=target_duration)
        rms = float(np.sqrt(np.mean(np.square(y)))) if len(y) else 1.0
        return [win], [max(rms, 1e-6)]

    starts = list(range(0, current_len - target_len + 1, hop_len))
    if starts[-1] != current_len - target_len:
        starts.append(current_len - target_len)

    if len(starts) > max_windows:
        idx = np.linspace(0, len(starts) - 1, max_windows, dtype=int)
        starts = [starts[i] for i in idx]

    raw_windows = [y[s : s + target_len].astype(np.float32) for s in starts]
    rms_values = [float(np.sqrt(np.mean(np.square(w)))) for w in raw_windows]
    peak_rms = max(rms_values) if rms_values else 0.0

    # Keep active speech windows (> -30 dB relative to the loudest window)
    active_pairs = [
        (normalize_audio(w), r)
        for w, r in zip(raw_windows, rms_values)
        if peak_rms > 0 and r >= peak_rms * 0.032
    ]
    if not active_pairs:
        active_pairs = [(normalize_audio(w), max(r, 1e-6)) for w, r in zip(raw_windows, rms_values)]

    windows = [w for w, _ in active_pairs]
    weights = [r for _, r in active_pairs]
    return windows, weights


def preprocess_audio_for_windows(
    file_path: str | Path,
    sr: int = SAMPLE_RATE,
    target_duration: float = TARGET_DURATION,
    apply_noise_reduction: bool = True,
    validate_duration: bool = True,
) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray], List[float], Dict[str, Any]]:
    """
    Preprocess audio and return both the primary standardized window (for visuals)
    and overlapping windows covering the full utterance (for multi-window inference).
    """
    y_raw, loaded_sr, original_duration = load_raw_audio(
        file_path=file_path,
        sr=sr,
        validate_duration=validate_duration,
    )

    y = y_raw.copy()
    if apply_noise_reduction:
        y = reduce_noise(y, sr=loaded_sr)

    y_trimmed = trim_silence(y, sr=loaded_sr)
    trimmed_duration = float(len(y_trimmed) / loaded_sr)

    windows, weights = extract_overlapping_windows(
        y_trimmed, sr=loaded_sr, target_duration=target_duration
    )

    # Primary centered/highest-energy window for waveform/spectrogram display
    y_norm = normalize_audio(y_trimmed)
    y_std = standardize_duration(y_norm, sr=loaded_sr, target_duration=target_duration)
    y_std = normalize_audio(y_std)

    raw_rms = float(np.sqrt(np.mean(np.square(y_trimmed)))) if len(y_trimmed) else 0.0
    metadata: Dict[str, Any] = {
        "sample_rate": loaded_sr,
        "original_duration": round(original_duration, 2),
        "trimmed_duration": round(trimmed_duration, 2),
        "standardized_duration": round(len(y_std) / loaded_sr, 2),
        "num_samples": int(len(y_std)),
        "rms_energy": round(raw_rms, 4),
        "windows_analyzed": int(len(windows)),
    }
    return y_raw, y_std, windows, weights, metadata


def preprocess_audio(
    file_path: str | Path,
    sr: int = SAMPLE_RATE,
    target_duration: float = TARGET_DURATION,
    apply_noise_reduction: bool = True,
    validate_duration: bool = True,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Full preprocessing pipeline used identically in training and inference.

    Returns:
        y_raw: Resampled mono waveform before trimming/padding (for display).
        y_processed: Cleaned, trimmed, normalized, fixed-length waveform.
        metadata: Signal diagnostics dictionary.
    """
    y_raw, loaded_sr, original_duration = load_raw_audio(
        file_path=file_path,
        sr=sr,
        validate_duration=validate_duration,
    )

    y = y_raw.copy()
    if apply_noise_reduction:
        y = reduce_noise(y, sr=loaded_sr)

    y_trimmed = trim_silence(y, sr=loaded_sr)
    trimmed_duration = float(len(y_trimmed) / loaded_sr)

    y_norm = normalize_audio(y_trimmed)
    y_std = standardize_duration(y_norm, sr=loaded_sr, target_duration=target_duration)
    y_std = normalize_audio(y_std)

    if len(y_std) != TARGET_SAMPLES and target_duration == TARGET_DURATION:
        y_std = standardize_duration(y_std, sr=loaded_sr, target_duration=target_duration)

    rms_energy = float(np.sqrt(np.mean(np.square(y_std))))
    metadata: Dict[str, Any] = {
        "sample_rate": loaded_sr,
        "original_duration": round(original_duration, 2),
        "trimmed_duration": round(trimmed_duration, 2),
        "standardized_duration": round(len(y_std) / loaded_sr, 2),
        "num_samples": int(len(y_std)),
        "rms_energy": round(rms_energy, 4),
    }
    return y_raw, y_std, metadata
