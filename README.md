# Emotion Recognition from Speech (VocalSense AI)

An end-to-end **Speech Emotion Recognition (SER)** web application built with **Librosa**, **TensorFlow / Keras (LSTM & 1D-CNN)**, **Flask**, and **Bootstrap 5**.

---

## 1. Project Introduction

Human speech conveys rich emotional cues through pitch variations, speaking rate, vocal energy, and spectral timbre. **VocalSense AI** analyzes uploaded speech audio recordings, extracts multi-dimensional acoustic descriptors, and classifies vocal emotions into up to **8 supported categories**:

- **Happy**
- **Sad**
- **Angry**
- **Neutral**
- **Fearful**
- **Disgust**
- **Surprised**
- **Calm**

---

## 2. Problem Statement

Traditional text-based sentiment analysis ignores paralinguistic cues such as tone, pitch contour, and vocal intensity. Recognizing emotion directly from raw audio signals is challenging due to speaker variability, background noise, silence gaps, and varying utterance durations. A robust, leakage-free deep learning pipeline is needed to normalize speech signals and generalize across unseen speakers.

---

## 3. Project Objectives

1. Build a standardized speech preprocessing pipeline (resampling, noise reduction, silence trimming, peak normalization, and fixed-duration standardization).
2. Extract key acoustic features using Librosa: **MFCC**, **Chroma**, **Mel Spectrogram**, **Zero Crossing Rate (ZCR)**, and **Spectral Centroid**.
3. Prevent speaker identity data leakage using **speaker-disjoint** training, validation, and test splits.
4. Train and evaluate a stacked **LSTM** deep learning classifier (alongside an optional **1D-CNN** comparison model).
5. Provide an interactive dark-themed **Flask + Bootstrap 5** web dashboard for uploading audio, inspecting acoustic charts, and reviewing honest validation vs. test metrics.

---

## 4. Technologies Used

| Layer | Technologies |
| :--- | :--- |
| **Frontend** | HTML5, CSS3, JavaScript (ES6), Bootstrap 5, Bootstrap Icons, Chart.js |
| **Backend** | Python 3, Flask, Werkzeug |
| **Signal Processing** | Librosa, SoundFile, NoiseReduce, NumPy |
| **Deep Learning** | TensorFlow / Keras (Stacked LSTM & 1D-CNN), Scikit-learn |
| **Visualization** | Matplotlib, Seaborn, Pandas |

---

## 5. System Architecture

```text
EMRSP/
├── app.py                     # Flask web server & REST/HTML routes
├── requirements.txt           # Python package dependencies
├── README.md                  # Project documentation
├── dataset/
│   ├── RAVDESS/               # RAVDESS speech files
│   ├── TESS/                  # TESS speech files
│   └── EMO_DB/                # Berlin EMO-DB speech files
├── models/
│   ├── emotion_model.keras    # Trained primary LSTM model
│   ├── cnn_emotion_model.keras# Optional 1D-CNN comparison model
│   ├── label_encoder.pkl      # Scikit-learn LabelEncoder
│   └── feature_scaler.pkl     # Training-fit StandardScaler
├── src/
│   ├── config.py              # Paths, audio constants, emotion metadata
│   ├── dataset_loader.py      # Dataset parsers, downloader, speaker-disjoint splitter
│   ├── preprocessing.py       # Resampling, noise reduction, trimming, padding
│   ├── feature_extraction.py  # MFCC, Chroma, Mel, ZCR, Spectral Centroid & plots
│   ├── train_model.py         # LSTM & 1D-CNN training pipeline
│   ├── evaluate_model.py      # Validation/Test evaluation, confusion matrix, curves
│   └── predict.py             # Real-time inference using saved artifacts
├── templates/
│   ├── base.html              # Navigation & dark theme layout
│   ├── index.html             # Home landing page
│   ├── upload.html            # Drag-and-drop upload & playback preview
│   ├── results.html           # Prediction, probability chart, waveform & spectrograms
│   └── evaluation.html        # Validation vs. Test metrics & confusion matrix
├── static/
│   ├── css/styles.css         # Custom dark navy & purple AI dashboard styling
│   └── js/app.js              # Upload inspection & Chart.js rendering
└── outputs/
    ├── waveforms/             # Generated speech waveform PNGs
    ├── spectrograms/          # Generated MFCC & Mel Spectrogram PNGs
    └── evaluation/            # Learning curves, confusion matrix, JSON metrics
```

---

## 6. Dataset Information

The dataset loader (`src/dataset_loader.py`) supports three public Speech Emotion Recognition datasets:

1. **RAVDESS** (*Ryerson Audio-Visual Database of Emotional Speech and Song*):
   - 24 actors (12 male, 12 female), 1,440 speech utterances across all 8 emotions (`neutral`, `calm`, `happy`, `sad`, `angry`, `fearful`, `disgust`, `surprised`).
   - Speaker ID parsed from the 7th filename token (`Actor_01`–`Actor_24`).
2. **TESS** (*Toronto Emotional Speech Set*):
   - 2 female speakers (`OAF`, `YAF`), 2,800 utterances across 7 emotions.
3. **EMO-DB** (*Berlin Database of Emotional Speech*):
   - 10 German speakers, utterances mapped to `angry`, `happy`, `sad`, `fearful`, `disgust`, and `neutral`.

To prevent data leakage, `split_dataset_speaker_disjoint()` uses `StratifiedGroupKFold` grouped by `speaker_id` whenever 3 or more speakers are available so **no speaker appears in more than one split** (Train / Validation / Test).

---

## 7. Installation Instructions

```bash
# 1. Navigate to the project directory
cd /Users/parvezabbas/Desktop/EMRSP

# 2. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 3. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

> **Note for MP3/M4A decoding:** WAV, FLAC, and OGG work natively via `soundfile`. For MP3/M4A support, ensure `ffmpeg` is installed (`brew install ffmpeg` on macOS).

---

## 8. Dataset Setup Instructions

### Option A: Automatic Public Download (RAVDESS or EMO-DB)

```bash
python -m src.dataset_loader --download ravdess
# Optional: check speaker-disjoint split counts
python -m src.dataset_loader --summary
```

### Option B: Manual Placement

Download the official archives and place the `.wav` files into:
- `dataset/RAVDESS/` (from Zenodo record `1188976`, `Audio_Speech_Actors_01-24.zip`)
- `dataset/TESS/` (from University of Toronto / Kaggle TESS archive)
- `dataset/EMO_DB/` (from `http://emodb.bilderbar.info/download/download.zip`)

---

## 9. Model Training Instructions

Run the end-to-end training and evaluation pipeline:

```bash
python -m src.train_model --epochs 50 --batch-size 32
```

This script automatically:
1. Loads and speaker-splits the dataset.
2. Preprocesses every clip (22,050 Hz, noise reduction, silence trimming, normalization, 3.0s standardization).
3. Extracts `(130, 40)` MFCC sequences and fits `StandardScaler` **strictly on the training split**.
4. Trains the stacked **LSTM** model (and **1D-CNN** comparison model) with `ModelCheckpoint`, `EarlyStopping`, and `ReduceLROnPlateau`.
5. Saves `models/emotion_model.keras`, `models/cnn_emotion_model.keras`, `models/label_encoder.pkl`, `models/feature_scaler.pkl`, and evaluation artifacts under `outputs/evaluation/`.

---

## 10. How to Run the Application

```bash
source .venv/bin/activate
python app.py
```

Open your browser and visit: `http://127.0.0.1:5001` (port `5001` is used by default to avoid macOS ControlCenter AirPlay Receiver conflicts on port `5000`; override with `python app.py --port 8000`).

---

## 11. How to Upload Audio and Analyze Emotions

1. Click **Start Analysis** on the home page (or go to **Upload Audio**).
2. Drag and drop a `.wav`, `.mp3`, `.ogg`, `.flac`, or `.m4a` speech clip.
3. Preview the audio filename, duration, and playback directly in the browser.
4. Select the model architecture (**Stacked LSTM** or **1D-CNN**) and click **Analyze Emotion**.
5. Review the predicted emotion, confidence score, interactive probability chart, waveform, MFCC heatmap, and Mel Spectrogram.

---

## 12. Model Evaluation Results

Models were trained and evaluated on **RAVDESS + EMO-DB** (1,894 utterances across 34 speakers and all **8 emotion classes**: `angry`, `calm`, `disgust`, `fearful`, `happy`, `neutral`, `sad`, `surprised`) using **speaker-disjoint** splits (1,275 Train / 301 Validation / 318 Test) with `(130, 105)` frame-level features (40 MFCCs, 40 ΔMFCCs, 7 Spectral Contrast, 12 Chroma STFT, RMS, ZCR, Spectral Centroid, Rolloff, Bandwidth, Flatness):

| Model | Validation Accuracy | Validation Loss | Held-Out Test Accuracy | Test Macro F1 |
| :--- | :---: | :---: | :---: | :---: |
| **BiLSTM (Primary)** | 57.14% | 1.4956 | 59.43% | 58.41% |
| **1D-CNN (Comparison)** | 48.84% | 1.5907 | 49.69% | 49.67% |
| **Ensemble (BiLSTM + 1D-CNN)** | 55.81% | — | 58.81% | 58.43% |

*(Up from the previous 6-class EMO-DB-only LSTM baseline of 53.12% test accuracy / 48.69% Macro F1 / 15.38% `sad` recall; `sad` test recall is now 36.36% at 73% precision.)*

Full per-class precision, recall, F1-score, confusion matrix (`outputs/evaluation/confusion_matrix.png`), and learning curves (`outputs/evaluation/accuracy_loss_curves.png`) are stored in `outputs/evaluation/evaluation_metrics.json` and rendered on the `/evaluation` page. You can add **TESS** into `dataset/` and re-run `python -m src.train_model` at any time, or adopt a pretrained speech encoder (e.g. Wav2Vec 2.0 / Whisper SER) for stronger generalization on non-verbal crying and spontaneous real-world recordings.

---

## 13. Limitations and Future Enhancements

### Limitations
- **Cross-Speaker & Acoustic Domain Shift:** Acted studio datasets (like RAVDESS) differ from noisy real-world microphone recordings, which can lower confidence on unseen speakers or spontaneous speech.
- **Fixed 3.0s Window:** Clips longer than 3.0 seconds focus on the highest-energy 3.0s speech segment rather than aggregating multi-window emotions across long conversations.
- **Language & Cultural Bias:** Emotions trained on English/German corpora may generalize differently across other languages.

### Future Enhancements
- Real-time microphone streaming and chunked sliding-window emotion tracking.
- Pretrained self-supervised speech encoders (e.g., Wav2Vec 2.0 / HuBERT) fine-tuned alongside MFCCs.
- Multi-dataset domain adaptation combining RAVDESS, TESS, EMO-DB, and CREMA-D.
