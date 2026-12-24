"""Dataset discovery, label parsing, speaker-disjoint splitting, and MFCC preparation."""

from __future__ import annotations

import logging
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from tqdm import tqdm

from src.config import (
    DATASET_DIR,
    DATASET_MANIFEST_PATH,
    EMODB_DIR,
    OUTPUTS_DIR,
    RAVDESS_DIR,
    SUPPORTED_EMOTIONS,
    TESS_DIR,
)
from src.feature_extraction import extract_feature_sequence
from src.preprocessing import AudioValidationError, preprocess_audio

logger = logging.getLogger(__name__)

RAVDESS_EMOTION_MAP = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised",
}

TESS_EMOTION_MAP = {
    "angry": "angry",
    "disgust": "disgust",
    "fear": "fearful",
    "fearful": "fearful",
    "happy": "happy",
    "neutral": "neutral",
    "ps": "surprised",
    "pleasant_surprise": "surprised",
    "pleasant_surprised": "surprised",
    "surprised": "surprised",
    "sad": "sad",
}

EMODB_EMOTION_MAP = {
    "W": "angry",
    "F": "happy",
    "T": "sad",
    "A": "fearful",
    "E": "disgust",
    "N": "neutral",
    # 'L' = Langeweile (boredom), skipped because it is not in the 8 target emotions
}

RAVDESS_AUDIO_SPEECH_URL = (
    "https://zenodo.org/records/1188976/files/Audio_Speech_Actors_01-24.zip?download=1"
)
EMODB_URL = "http://emodb.bilderbar.info/download/download.zip"


def discover_ravdess(root: Path = RAVDESS_DIR) -> List[Dict[str, str]]:
    """Parse RAVDESS audio filenames (`03-01-XX-XX-XX-XX-XX.wav`)."""
    records: List[Dict[str, str]] = []
    if not root.exists():
        return records

    for wav_path in sorted(root.rglob("*.wav")):
        parts = wav_path.stem.split("-")
        if len(parts) != 7:
            continue
        emotion_code = parts[2]
        actor_code = parts[6]
        emotion = RAVDESS_EMOTION_MAP.get(emotion_code)
        if emotion is None:
            continue
        records.append(
            {
                "file_path": str(wav_path),
                "dataset": "RAVDESS",
                "speaker_id": f"ravdess_actor_{actor_code}",
                "emotion": emotion,
            }
        )
    return records


def discover_tess(root: Path = TESS_DIR) -> List[Dict[str, str]]:
    """Parse TESS audio filenames (`OAF_back_angry.wav`, `YAF_bite_ps.wav`, etc.)."""
    records: List[Dict[str, str]] = []
    if not root.exists():
        return records

    for wav_path in sorted(root.rglob("*.wav")):
        stem_lower = wav_path.stem.lower()
        parent_lower = wav_path.parent.name.lower()

        speaker = "unknown"
        if stem_lower.startswith("oaf") or parent_lower.startswith("oaf"):
            speaker = "tess_OAF"
        elif stem_lower.startswith("yaf") or parent_lower.startswith("yaf"):
            speaker = "tess_YAF"

        emotion: Optional[str] = None
        for key, mapped in sorted(TESS_EMOTION_MAP.items(), key=lambda kv: -len(kv[0])):
            if stem_lower.endswith(f"_{key}") or f"_{key}" in parent_lower or parent_lower == key:
                emotion = mapped
                break

        if emotion is None:
            continue

        records.append(
            {
                "file_path": str(wav_path),
                "dataset": "TESS",
                "speaker_id": speaker,
                "emotion": emotion,
            }
        )
    return records


def discover_emodb(root: Path = EMODB_DIR) -> List[Dict[str, str]]:
    """Parse Berlin EMO-DB filenames (`03a01Fa.wav` -> speaker 03, emotion F)."""
    records: List[Dict[str, str]] = []
    if not root.exists():
        return records

    for wav_path in sorted(root.rglob("*.wav")):
        stem = wav_path.stem
        if len(stem) < 6 or not stem[:2].isdigit():
            continue
        emotion_char = stem[5].upper()
        emotion = EMODB_EMOTION_MAP.get(emotion_char)
        if emotion is None:
            continue
        records.append(
            {
                "file_path": str(wav_path),
                "dataset": "EMO-DB",
                "speaker_id": f"emodb_{stem[:2]}",
                "emotion": emotion,
            }
        )
    return records


def load_dataset_records(dataset_dir: Path = DATASET_DIR) -> pd.DataFrame:
    """Discover all available speech emotion files across RAVDESS, TESS, and EMO-DB."""
    records: List[Dict[str, str]] = []
    records.extend(discover_ravdess(dataset_dir / "RAVDESS"))
    records.extend(discover_tess(dataset_dir / "TESS"))
    records.extend(discover_emodb(dataset_dir / "EMO_DB"))

    if not records:
        raise FileNotFoundError(
            "No speech emotion dataset audio files were found in 'dataset/RAVDESS', "
            "'dataset/TESS', or 'dataset/EMO_DB'. Please follow README.md to download "
            "a dataset or run: python -m src.dataset_loader --download ravdess"
        )

    df = pd.DataFrame(records)
    df = df[df["emotion"].isin(SUPPORTED_EMOTIONS)].reset_index(drop=True)
    return df


def split_dataset_speaker_disjoint(
    df: pd.DataFrame,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Split dataset into train (~70%), validation (~15%), and test (~15%) splits.

    Keeps speakers completely separated across splits whenever >= 5 speakers exist
    to eliminate speaker identity data leakage.
    """
    df = df.copy()
    n_speakers = df["speaker_id"].nunique()

    if n_speakers < 3:
        logger.warning(
            "Only %d unique speaker(s) found. Falling back to stratified utterance split "
            "(speaker-disjoint 3-way split requires at least 3 speakers).",
            n_speakers,
        )
        train_idx, temp_idx = train_test_split(
            df.index,
            test_size=0.30,
            stratify=df["emotion"],
            random_state=random_state,
        )
        val_idx, test_idx = train_test_split(
            temp_idx,
            test_size=0.50,
            stratify=df.loc[temp_idx, "emotion"],
            random_state=random_state,
        )
        df.loc[train_idx, "split"] = "train"
        df.loc[val_idx, "split"] = "val"
        df.loc[test_idx, "split"] = "test"
        return df

    # Use StratifiedGroupKFold (~6 folds -> 1 val fold (~16.7%), 1 test fold (~16.7%), 4 train folds)
    n_splits = min(6, n_speakers)
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    folds = list(sgkf.split(df, df["emotion"], df["speaker_id"]))

    # Pick val and test folds that best cover the emotion classes
    all_classes = set(df["emotion"].unique())
    best_pair: Optional[Tuple[int, int]] = None
    best_score = -1

    for i in range(len(folds)):
        for j in range(i + 1, len(folds)):
            val_classes = set(df.iloc[folds[i][1]]["emotion"].unique())
            test_classes = set(df.iloc[folds[j][1]]["emotion"].unique())
            score = len(val_classes) + len(test_classes)
            if val_classes == all_classes and test_classes == all_classes:
                best_pair = (i, j)
                best_score = score
                break
            if score > best_score:
                best_score = score
                best_pair = (i, j)
        if best_pair and best_score == 2 * len(all_classes):
            break

    val_fold_idx, test_fold_idx = best_pair  # type: ignore[misc]
    val_indices = folds[val_fold_idx][1]
    test_indices = folds[test_fold_idx][1]

    df["split"] = "train"
    df.loc[df.index[val_indices], "split"] = "val"
    df.loc[df.index[test_indices], "split"] = "test"

    train_spk = set(df[df["split"] == "train"]["speaker_id"])
    val_spk = set(df[df["split"] == "val"]["speaker_id"])
    test_spk = set(df[df["split"] == "test"]["speaker_id"])
    assert train_spk.isdisjoint(val_spk) and train_spk.isdisjoint(test_spk) and val_spk.isdisjoint(test_spk), (
        "Speaker leakage detected across splits!"
    )
    return df


def prepare_dataset_features(
    dataset_dir: Path = DATASET_DIR,
    apply_noise_reduction: bool = True,
    save_manifest: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    """
    Load dataset metadata, create speaker-disjoint splits, preprocess audio, and extract MFCCs.

    Returns:
        X: Float32 array of shape (N, time_steps, n_mfcc)
        y: String array of emotion labels of shape (N,)
        splits: String array of 'train' / 'val' / 'test' of shape (N,)
        manifest_df: DataFrame with file paths, speaker IDs, emotions, splits, and durations
    """
    df = load_dataset_records(dataset_dir)
    df = split_dataset_speaker_disjoint(df)

    features_list: List[np.ndarray] = []
    valid_rows: List[Dict[str, object]] = []

    print(
        f"Processing {len(df)} audio files across {df['dataset'].unique().tolist()} "
        f"({df['speaker_id'].nunique()} speakers)..."
    )
    for row in tqdm(df.itertuples(index=False), total=len(df), desc="Extracting features"):
        try:
            _, y_proc, meta = preprocess_audio(
                row.file_path,
                apply_noise_reduction=apply_noise_reduction,
                validate_duration=False,
            )
            feat_seq = extract_feature_sequence(y_proc)
            features_list.append(feat_seq)
            valid_rows.append(
                {
                    "file_path": row.file_path,
                    "dataset": row.dataset,
                    "speaker_id": row.speaker_id,
                    "emotion": row.emotion,
                    "split": row.split,
                    "original_duration": meta["original_duration"],
                    "rms_energy": meta["rms_energy"],
                }
            )
        except AudioValidationError as exc:
            logger.warning("Skipping invalid audio %s: %s", row.file_path, exc)

    if not features_list:
        raise RuntimeError("No valid audio samples could be extracted from the dataset.")

    manifest_df = pd.DataFrame(valid_rows)
    if save_manifest:
        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        manifest_df.to_csv(DATASET_MANIFEST_PATH, index=False)

    X = np.stack(features_list, axis=0).astype(np.float32)
    y = manifest_df["emotion"].to_numpy()
    splits = manifest_df["split"].to_numpy()
    return X, y, splits, manifest_df


def download_dataset(name: str) -> Path:
    """Download and extract a supported public SER dataset (ravdess or emodb)."""
    name_lower = name.lower().strip()
    if name_lower == "ravdess":
        url = RAVDESS_AUDIO_SPEECH_URL
        target_dir = RAVDESS_DIR
        zip_path = DATASET_DIR / "ravdess_speech.zip"
    elif name_lower in {"emodb", "emo-db", "emo_db"}:
        url = EMODB_URL
        target_dir = EMODB_DIR
        zip_path = DATASET_DIR / "emodb.zip"
    else:
        raise ValueError("Supported auto-download datasets: 'ravdess', 'emodb'.")

    target_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {name_lower.upper()} from {url} ...")

    for attempt in range(1, 6):
        existing_bytes = zip_path.stat().st_size if zip_path.exists() else 0
        headers = {"Range": f"bytes={existing_bytes}-"} if existing_bytes > 0 else {}
        try:
            with requests.get(url, headers=headers, stream=True, timeout=(20, 120)) as resp:
                if resp.status_code == 416:
                    break
                resp.raise_for_status()
                is_resume = resp.status_code == 206 and existing_bytes > 0
                mode = "ab" if is_resume else "wb"
                remaining = int(resp.headers.get("content-length", 0))
                total = existing_bytes + remaining if is_resume else remaining
                with open(zip_path, mode) as f, tqdm(
                    total=total if total > 0 else None,
                    initial=existing_bytes if is_resume else 0,
                    unit="B",
                    unit_scale=True,
                    desc=zip_path.name,
                ) as pbar:
                    for chunk in resp.iter_content(chunk_size=1024 * 128):
                        if chunk:
                            f.write(chunk)
                            pbar.update(len(chunk))
            break
        except requests.RequestException as exc:
            if attempt == 5:
                raise
            logger.warning("Download interrupted (%s); retrying (%d/5)...", exc, attempt)

    print(f"Extracting {zip_path.name} into {target_dir} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(target_dir)
    zip_path.unlink(missing_ok=True)
    print(f"{name_lower.upper()} ready at {target_dir}")
    return target_dir


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="SER dataset loader and downloader")
    parser.add_argument(
        "--download",
        choices=["ravdess", "emodb"],
        help="Download and extract a public SER dataset",
    )
    parser.add_argument(
        "--summary",
        action="store_true",
        help="Scan datasets and print speaker/emotion distribution",
    )
    args = parser.parse_args()

    if args.download:
        download_dataset(args.download)
    if args.summary or not args.download:
        df_records = load_dataset_records()
        df_split = split_dataset_speaker_disjoint(df_records)
        print("\nDataset Summary:")
        print(df_split.groupby(["dataset", "split"])["emotion"].count())
        print("\nEmotion Distribution:")
        print(pd.crosstab(df_split["emotion"], df_split["split"]))
