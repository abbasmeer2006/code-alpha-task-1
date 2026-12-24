"""Flask Web Application for AI-Based Speech Emotion Recognition (SER)."""

from __future__ import annotations

import json
import re
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

from flask import (
    Flask,
    abort,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    send_from_directory,
    url_for,
)
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.utils import secure_filename

from src.config import (
    ALLOWED_EXTENSIONS,
    CNN_MODEL_PATH,
    EMOTION_METADATA,
    EVALUATION_DIR,
    EVALUATION_METRICS_PATH,
    MAX_UPLOAD_BYTES,
    OUTPUTS_DIR,
    SPECTROGRAMS_DIR,
    SUPPORTED_EMOTIONS,
    UPLOADS_DIR,
    WAVEFORMS_DIR,
    ensure_directories,
)
from src.predict import is_model_ready, predict_emotion
from src.preprocessing import AudioValidationError

RESULTS_CACHE_DIR = OUTPUTS_DIR / "results_cache"
SAFE_ID_RE = re.compile(r"^[a-f0-9]{32}$")
SAFE_FILENAME_RE = re.compile(r"^[A-Za-z0-9_.-]+$")


def create_app() -> Flask:
    """Create and configure the Flask SER application."""
    ensure_directories()
    RESULTS_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    app = Flask(__name__)
    app.secret_key = "ser-speech-emotion-recognition-dev-key"
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES

    def _allowed_file(filename: str) -> bool:
        return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

    def _load_evaluation_metrics() -> Optional[Dict[str, Any]]:
        if not EVALUATION_METRICS_PATH.exists():
            return None
        try:
            with open(EVALUATION_METRICS_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:  # noqa: BLE001
            return None

    def _save_result(result_id: str, payload: Dict[str, Any]) -> None:
        with open(RESULTS_CACHE_DIR / f"{result_id}.json", "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    def _load_result(result_id: str) -> Optional[Dict[str, Any]]:
        if not SAFE_ID_RE.match(result_id):
            return None
        path = RESULTS_CACHE_DIR / f"{result_id}.json"
        if not path.exists():
            return None
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    @app.context_processor
    def inject_globals() -> Dict[str, Any]:
        ready, ready_msg = is_model_ready()
        return {
            "model_ready": ready,
            "model_status_message": ready_msg,
            "cnn_available": CNN_MODEL_PATH.exists(),
            "emotion_meta": EMOTION_METADATA,
            "supported_emotions": SUPPORTED_EMOTIONS,
            "max_upload_mb": MAX_UPLOAD_BYTES // (1024 * 1024),
        }

    @app.errorhandler(RequestEntityTooLarge)
    def handle_file_too_large(_err: RequestEntityTooLarge):
        max_mb = MAX_UPLOAD_BYTES // (1024 * 1024)
        message = f"Uploaded audio exceeds the {max_mb} MB size limit."
        if request.path.startswith("/api/"):
            return jsonify({"error": message}), 413
        flash(message, "danger")
        return redirect(url_for("upload_page"))

    @app.route("/")
    def index():
        eval_data = _load_evaluation_metrics()
        return render_template("index.html", eval_data=eval_data)

    @app.route("/upload", methods=["GET"])
    def upload_page():
        return render_template("upload.html")

    @app.route("/analyze", methods=["POST"])
    def analyze_audio():
        ready, ready_msg = is_model_ready()
        if not ready:
            flash(ready_msg, "warning")
            return redirect(url_for("upload_page"))

        if "audio_file" not in request.files:
            flash("Please select an audio file before clicking Analyze Emotion.", "danger")
            return redirect(url_for("upload_page"))

        uploaded = request.files["audio_file"]
        raw_filename = uploaded.filename or ""
        if raw_filename.strip() == "":
            flash("No file was chosen. Please select a WAV, MP3, OGG, FLAC, or M4A file.", "danger")
            return redirect(url_for("upload_page"))

        safe_display_name = secure_filename(raw_filename) or "uploaded_audio.wav"
        if not _allowed_file(safe_display_name):
            flash(
                "Unsupported audio format. Supported formats: WAV, MP3, OGG, FLAC, M4A, WEBM.",
                "danger",
            )
            return redirect(url_for("upload_page"))

        ext = safe_display_name.rsplit(".", 1)[1].lower()
        result_id = uuid.uuid4().hex
        stored_filename = f"{result_id}.{ext}"
        stored_path = UPLOADS_DIR / stored_filename

        model_type = request.form.get("model_type", "ensemble").strip().lower()
        if model_type not in {"ensemble", "lstm", "cnn"}:
            model_type = "ensemble"

        try:
            uploaded.save(stored_path)
            prediction = predict_emotion(
                audio_path=stored_path,
                file_stem=result_id,
                model_type=model_type,
            )
            prediction["result_id"] = result_id
            prediction["display_filename"] = safe_display_name
            prediction["audio_filename"] = stored_filename
            _save_result(result_id, prediction)
            return redirect(url_for("results_page", result_id=result_id))
        except AudioValidationError as exc:
            stored_path.unlink(missing_ok=True)
            flash(str(exc), "danger")
            return redirect(url_for("upload_page"))
        except FileNotFoundError as exc:
            stored_path.unlink(missing_ok=True)
            flash(str(exc), "warning")
            return redirect(url_for("upload_page"))
        except Exception:  # noqa: BLE001 - never expose internal tracebacks/paths to user
            stored_path.unlink(missing_ok=True)
            flash(
                "An unexpected error occurred while processing the audio file. Please try another file.",
                "danger",
            )
            return redirect(url_for("upload_page"))

    @app.route("/api/analyze", methods=["POST"])
    def api_analyze_audio():
        ready, ready_msg = is_model_ready()
        if not ready:
            return jsonify({"error": ready_msg}), 503

        if "audio_file" not in request.files:
            return jsonify({"error": "Missing 'audio_file' form field."}), 400

        uploaded = request.files["audio_file"]
        raw_filename = uploaded.filename or ""
        safe_display_name = secure_filename(raw_filename) or "uploaded_audio.wav"
        if not raw_filename.strip() or not _allowed_file(safe_display_name):
            return jsonify({"error": "Invalid or unsupported audio file format."}), 400

        ext = safe_display_name.rsplit(".", 1)[1].lower()
        result_id = uuid.uuid4().hex
        stored_filename = f"{result_id}.{ext}"
        stored_path = UPLOADS_DIR / stored_filename
        model_type = request.form.get("model_type", "ensemble").strip().lower()
        if model_type not in {"ensemble", "lstm", "cnn"}:
            model_type = "ensemble"

        try:
            uploaded.save(stored_path)
            prediction = predict_emotion(
                audio_path=stored_path,
                file_stem=result_id,
                model_type=model_type,
            )
            prediction["result_id"] = result_id
            prediction["display_filename"] = safe_display_name
            prediction["audio_filename"] = stored_filename
            _save_result(result_id, prediction)
            return jsonify(prediction), 200
        except AudioValidationError as exc:
            stored_path.unlink(missing_ok=True)
            return jsonify({"error": str(exc)}), 422
        except Exception:  # noqa: BLE001
            stored_path.unlink(missing_ok=True)
            return jsonify({"error": "Failed to process audio file."}), 500

    @app.route("/results")
    def results_latest():
        cached = sorted(
            RESULTS_CACHE_DIR.glob("*.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if not cached:
            flash("Upload a speech sample first to view emotion analysis results.", "info")
            return redirect(url_for("upload_page"))
        return redirect(url_for("results_page", result_id=cached[0].stem))

    @app.route("/results/<result_id>")
    def results_page(result_id: str):
        result = _load_result(result_id)
        if result is None:
            flash("Analysis result not found or expired. Please upload an audio file.", "warning")
            return redirect(url_for("upload_page"))
        return render_template("results.html", result=result)

    @app.route("/evaluation")
    def evaluation_page():
        eval_data = _load_evaluation_metrics()
        return render_template("evaluation.html", eval_data=eval_data)

    @app.route("/media/audio/<filename>")
    def serve_uploaded_audio(filename: str):
        if not SAFE_FILENAME_RE.match(filename):
            abort(404)
        file_path = UPLOADS_DIR / filename
        if not file_path.exists():
            abort(404)
        return send_from_directory(UPLOADS_DIR, filename)

    @app.route("/media/outputs/<category>/<filename>")
    def serve_output_image(category: str, filename: str):
        if not SAFE_FILENAME_RE.match(filename):
            abort(404)
        directory_map = {
            "waveforms": WAVEFORMS_DIR,
            "spectrograms": SPECTROGRAMS_DIR,
            "evaluation": EVALUATION_DIR,
        }
        target_dir = directory_map.get(category)
        if target_dir is None or not (target_dir / filename).exists():
            abort(404)
        return send_from_directory(target_dir, filename)

    @app.route("/api/health")
    def api_health():
        ready, msg = is_model_ready()
        return jsonify(
            {
                "status": "ok",
                "model_ready": ready,
                "message": msg,
                "cnn_available": CNN_MODEL_PATH.exists(),
            }
        )

    return app


app = create_app()

if __name__ == "__main__":
    import argparse
    import os
    from waitress import serve

    parser = argparse.ArgumentParser(description="Run the VocalSense AI SER web server")
    parser.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "5001")))
    parser.add_argument("--debug", action="store_true", help="Use Flask reloader in debug mode")
    args = parser.parse_args()

    url = f"http://{args.host}:{args.port}"
    print(f"\nVocalSense AI (Speech Emotion Recognition) is running at: {url}")
    print("Open that URL in your browser. Press CTRL+C to stop the server.\n", flush=True)

    if args.debug:
        app.run(host=args.host, port=args.port, debug=True)
    else:
        serve(app, host=args.host, port=args.port, threads=4)
