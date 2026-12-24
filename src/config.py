"""Central configuration for the Speech Emotion Recognition (SER) project."""

import os
from pathlib import Path

# Project directory layout
BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset"
RAVDESS_DIR = DATASET_DIR / "RAVDESS"
TESS_DIR = DATASET_DIR / "TESS"
EMODB_DIR = DATASET_DIR / "EMO_DB"

MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"

# Ensure Matplotlib and Keras use writable local caches inside outputs/
_MPL_CACHE_DIR = OUTPUTS_DIR / ".mplconfig"
_MPL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_MPL_CACHE_DIR))

_KERAS_CACHE_DIR = OUTPUTS_DIR / ".keras"
_KERAS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("KERAS_HOME", str(_KERAS_CACHE_DIR))
WAVEFORMS_DIR = OUTPUTS_DIR / "waveforms"
SPECTROGRAMS_DIR = OUTPUTS_DIR / "spectrograms"
EVALUATION_DIR = OUTPUTS_DIR / "evaluation"
UPLOADS_DIR = BASE_DIR / "uploads"

# Trained model artifact paths
LSTM_MODEL_PATH = MODELS_DIR / "emotion_model.keras"
CNN_MODEL_PATH = MODELS_DIR / "cnn_emotion_model.keras"
LABEL_ENCODER_PATH = MODELS_DIR / "label_encoder.pkl"
SCALER_PATH = MODELS_DIR / "feature_scaler.pkl"
TRAINING_HISTORY_PATH = EVALUATION_DIR / "training_history.json"
EVALUATION_METRICS_PATH = EVALUATION_DIR / "evaluation_metrics.json"
DATASET_MANIFEST_PATH = OUTPUTS_DIR / "dataset_manifest.csv"

# Speech signal processing constants
SAMPLE_RATE = 22050
TARGET_DURATION = 3.0  # seconds
TARGET_SAMPLES = int(SAMPLE_RATE * TARGET_DURATION)
N_MFCC = 40
N_FFT = 2048
HOP_LENGTH = 512
N_MELS = 128
TRIM_TOP_DB = 25

# Expected MFCC sequence dimensions for 3.0s at 22050 Hz, hop_length=512
EXPECTED_TIME_STEPS = 1 + (TARGET_SAMPLES // HOP_LENGTH)  # 130 frames

# Upload validation limits
ALLOWED_EXTENSIONS = {"wav", "mp3", "ogg", "flac", "m4a", "webm"}
MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB
MIN_AUDIO_DURATION = 0.3  # seconds
MAX_AUDIO_DURATION = 60.0  # seconds

# Canonical emotion list and UI metadata
SUPPORTED_EMOTIONS = [
    "angry",
    "calm",
    "disgust",
    "fearful",
    "happy",
    "neutral",
    "sad",
    "surprised",
]

EMOTION_METADATA = {
    "happy": {
        "label": "Happy",
        "color": "#22c55e",
        "accent": "rgba(34, 197, 94, 0.20)",
        "icon": "bi-emoji-laughing-fill",
        "emoji": "😄",
        "description": "Elevated pitch variability, energetic vocal bursts, and bright spectral tilt.",
    },
    "sad": {
        "label": "Sad",
        "color": "#38bdf8",
        "accent": "rgba(56, 189, 248, 0.20)",
        "icon": "bi-emoji-frown-fill",
        "emoji": "😢",
        "description": "Lower vocal intensity, slower articulation rate, and reduced high-frequency energy.",
    },
    "angry": {
        "label": "Angry",
        "color": "#ef4444",
        "accent": "rgba(239, 68, 68, 0.20)",
        "icon": "bi-emoji-angry-fill",
        "emoji": "😠",
        "description": "High vocal energy, sharper spectral centroid, and elevated zero-crossing dynamics.",
    },
    "neutral": {
        "label": "Neutral",
        "color": "#94a3b8",
        "accent": "rgba(148, 163, 184, 0.20)",
        "icon": "bi-emoji-neutral-fill",
        "emoji": "😐",
        "description": "Balanced vocal amplitude, steady pitch contour, and moderate speech cadence.",
    },
    "fearful": {
        "label": "Fearful",
        "color": "#a855f7",
        "accent": "rgba(168, 85, 247, 0.20)",
        "icon": "bi-exclamation-triangle-fill",
        "emoji": "😨",
        "description": "Irregular formant transitions, raised fundamental frequency, and tense articulation.",
    },
    "disgust": {
        "label": "Disgust",
        "color": "#84cc16",
        "accent": "rgba(132, 204, 22, 0.20)",
        "icon": "bi-emoji-expressionless-fill",
        "emoji": "🤢",
        "description": "Lowered resonance emphasis, compressed dynamic range, and distinctive cepstral cues.",
    },
    "surprised": {
        "label": "Surprised",
        "color": "#f59e0b",
        "accent": "rgba(245, 158, 11, 0.20)",
        "icon": "bi-emoji-surprise-fill",
        "emoji": "😲",
        "description": "Abrupt onset energy spikes, rapid pitch excursion, and wide spectral bandwidth.",
    },
    "calm": {
        "label": "Calm",
        "color": "#2dd4bf",
        "accent": "rgba(45, 212, 191, 0.20)",
        "icon": "bi-wind",
        "emoji": "😌",
        "description": "Smooth amplitude envelope, gentle spectral slope, and relaxed vocal prosody.",
    },
}


def ensure_directories() -> None:
    """Create all required project directories if they do not exist."""
    for path in (
        RAVDESS_DIR,
        TESS_DIR,
        EMODB_DIR,
        MODELS_DIR,
        WAVEFORMS_DIR,
        SPECTROGRAMS_DIR,
        EVALUATION_DIR,
        UPLOADS_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)
