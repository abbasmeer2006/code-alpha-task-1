"""Verification tests for preprocessing, feature extraction, and Flask application routes."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from app import app
from src.config import DATASET_MANIFEST_PATH, SAMPLE_RATE, TARGET_SAMPLES
from src.feature_extraction import extract_all_features, extract_mfcc_sequence
from src.predict import is_model_ready
from src.preprocessing import AudioValidationError, preprocess_audio


class TestSERPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.client = app.test_client()
        self.tmpdir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmpdir.name)

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def _create_tone_wav(self, filename: str, duration: float = 2.0, amplitude: float = 0.5) -> Path:
        t = np.linspace(0, duration, int(SAMPLE_RATE * duration), endpoint=False)
        waveform = amplitude * (
            0.6 * np.sin(2 * np.pi * 220 * t) + 0.4 * np.sin(2 * np.pi * 440 * t)
        )
        out_path = self.tmp_path / filename
        sf.write(out_path, waveform.astype(np.float32), SAMPLE_RATE)
        return out_path

    def test_preprocessing_and_feature_shapes(self) -> None:
        wav_path = self._create_tone_wav("speech_sample.wav", duration=2.2)
        _, y_proc, meta = preprocess_audio(wav_path)
        self.assertEqual(len(y_proc), TARGET_SAMPLES)
        self.assertEqual(meta["sample_rate"], SAMPLE_RATE)

        mfcc_seq = extract_mfcc_sequence(y_proc)
        self.assertEqual(mfcc_seq.shape, (130, 40))

        all_feats = extract_all_features(y_proc)
        self.assertEqual(all_feats["mel_spectrogram_db"].shape[0], 128)
        self.assertEqual(all_feats["chroma"].shape[0], 12)
        self.assertIn("zcr_mean", all_feats["summary"])
        self.assertIn("spectral_centroid_hz", all_feats["summary"])

    def test_validation_rejects_short_and_silent_audio(self) -> None:
        short_wav = self._create_tone_wav("too_short.wav", duration=0.1)
        with self.assertRaises(AudioValidationError):
            preprocess_audio(short_wav, validate_duration=True)

        silent_wav = self._create_tone_wav("silent.wav", duration=1.5, amplitude=0.0)
        with self.assertRaises(AudioValidationError):
            preprocess_audio(silent_wav, validate_duration=True)

    def test_flask_pages_and_error_handling(self) -> None:
        for route in ("/", "/upload", "/evaluation"):
            resp = self.client.get(route)
            self.assertEqual(resp.status_code, 200)

        health = self.client.get("/api/health")
        self.assertEqual(health.status_code, 200)
        payload = json.loads(health.data)
        self.assertEqual(payload["status"], "ok")

        # Reject unsupported extension cleanly without exposing server paths
        resp_bad_ext = self.client.post(
            "/api/analyze",
            data={"audio_file": (io.BytesIO(b"not audio"), "malware.exe")},
            content_type="multipart/form-data",
        )
        self.assertIn(resp_bad_ext.status_code, (400, 503))
        self.assertNotIn("/Users/", resp_bad_ext.get_data(as_text=True))

        # Reject corrupted WAV bytes cleanly
        resp_corrupt = self.client.post(
            "/api/analyze",
            data={"audio_file": (io.BytesIO(b"RIFFcorruptedwavdata"), "broken.wav")},
            content_type="multipart/form-data",
        )
        self.assertIn(resp_corrupt.status_code, (422, 503))
        self.assertNotIn("/Users/", resp_corrupt.get_data(as_text=True))

    def test_end_to_end_prediction_on_held_out_test_audio(self) -> None:
        ready, _ = is_model_ready()
        if not ready or not DATASET_MANIFEST_PATH.exists():
            self.skipTest("Trained model or dataset manifest not present.")

        import pandas as pd

        manifest = pd.read_csv(DATASET_MANIFEST_PATH)
        test_rows = manifest[manifest["split"] == "test"]
        self.assertGreater(len(test_rows), 0)
        sample_path = Path(test_rows.iloc[0]["file_path"])

        with open(sample_path, "rb") as f:
            resp = self.client.post(
                "/api/analyze",
                data={"audio_file": (f, sample_path.name), "model_type": "lstm"},
                content_type="multipart/form-data",
            )

        self.assertEqual(resp.status_code, 200)
        data = json.loads(resp.data)
        self.assertIn("predicted_emotion", data)
        self.assertIn("confidence", data)
        self.assertGreater(data["confidence"], 0.0)
        self.assertLessEqual(data["confidence"], 100.0)
        self.assertEqual(len(data["probabilities"]), manifest["emotion"].nunique())

        # Verify result page and generated image endpoints return 200 OK
        res_page = self.client.get(f"/results/{data['result_id']}")
        self.assertEqual(res_page.status_code, 200)
        self.assertIn(data["predicted_emotion"], res_page.get_data(as_text=True))

        wf_resp = self.client.get(f"/media/outputs/waveforms/{data['visualizations']['waveform']}")
        mfcc_resp = self.client.get(f"/media/outputs/spectrograms/{data['visualizations']['mfcc']}")
        mel_resp = self.client.get(f"/media/outputs/spectrograms/{data['visualizations']['mel_spectrogram']}")
        audio_resp = self.client.get(f"/media/audio/{data['audio_filename']}")
        for media_resp in (wf_resp, mfcc_resp, mel_resp, audio_resp):
            self.assertEqual(media_resp.status_code, 200)
            media_resp.close()


if __name__ == "__main__":
    unittest.main()
