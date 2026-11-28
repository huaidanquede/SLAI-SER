"""Local browser demo for the official emotion2vec+ classifier."""
from __future__ import annotations

import argparse
from math import gcd
from pathlib import Path
from threading import Lock
from time import perf_counter

import numpy as np
import torch
from flask import Flask, jsonify, request
from scipy.signal import resample_poly
from werkzeug.exceptions import RequestEntityTooLarge

MODEL = "iic/emotion2vec_plus_base"
VAD_MODEL = "iic/speech_fsmn_vad_zh-cn-16k-common-pytorch"
RATE = 16_000
LABELS = ("angry", "disgusted", "fearful", "happy", "neutral", "other", "sad", "surprised", "<unk>")


def resample(audio: np.ndarray, source_rate: int) -> np.ndarray:
    if source_rate == RATE:
        return audio
    divisor = gcd(RATE, source_rate)
    return resample_poly(audio, RATE // divisor, source_rate // divisor).astype(np.float32)


class Predictor:
    def __init__(self, model_path: str | None, device: torch.device, window_sec: float, min_speech_ms: float, silence_dbfs: float):
        from funasr import AutoModel

        if not 0.5 <= window_sec <= 10:
            raise ValueError("window_sec must be between 0.5 and 10 seconds")
        self.window_sec = window_sec
        self.min_speech_ms = min_speech_ms
        self.min_rms = 10 ** (silence_dbfs / 20)
        self.vad = AutoModel(model=VAD_MODEL, hub="ms", device="cpu", ncpu=4, disable_update=True)
        self.model = AutoModel(model=model_path or MODEL, hub="ms", device=str(device), ncpu=4, disable_update=True)
        self.device = str(device)
        self.lock = Lock()

    def _speech_status(self, audio: np.ndarray) -> str | None:
        if float(np.std(audio)) < self.min_rms:
            return "quiet"
        (result,) = self.vad.generate(input=audio, cache={}, is_final=True, disable_pbar=True)
        duration = audio.size * 1000 / RATE
        spoken = sum(max(0, min(end, duration) - max(start, 0)) for start, end in result["value"])
        return "no_speech" if spoken < self.min_speech_ms else None

    @torch.inference_mode()
    def predict(self, audio: np.ndarray, source_rate: int) -> dict:
        start = perf_counter()
        audio = resample(audio, source_rate)
        status = self._speech_status(audio)
        if status:
            return {"status": status}
        (result,) = self.model.generate(input=audio, granularity="utterance", extract_embedding=False, disable_pbar=True)
        labels = [str(label).rsplit("/", 1)[-1] for label in result["labels"]]
        scores = np.asarray(result["scores"], dtype=float)
        if set(labels) != set(LABELS) or scores.shape != (len(labels),):
            raise RuntimeError("Unexpected emotion2vec output labels")
        probabilities = dict(zip(labels, scores.tolist()))
        return {
            "status": "ok",
            "labels": [labels[int(scores.argmax())]],
            "probabilities": probabilities,
            "inference_ms": round((perf_counter() - start) * 1000),
        }


def create_app(predictor: Predictor) -> Flask:
    app = Flask(__name__, static_folder=str(Path(__file__).with_name("web")), static_url_path="/assets")
    app.config["MAX_CONTENT_LENGTH"] = round(predictor.window_sec * 192_000) * 4

    @app.get("/")
    def index():
        return app.send_static_file("index.html")

    @app.get("/api/model")
    def model_info():
        return jsonify({"classes": list(LABELS), "source": "official", "model": MODEL, "device": predictor.device,
                        "window_sec": predictor.window_sec, "min_window_sec": 0.5, "interval_sec": 1.0})

    @app.errorhandler(RequestEntityTooLarge)
    def too_large(_error):
        return jsonify(error="audio window is too long"), 413

    @app.post("/api/predict")
    def predict():
        source_rate = request.args.get("sample_rate", type=int)
        if source_rate is None or not 8_000 <= source_rate <= 192_000:
            return jsonify(error="sample_rate must be between 8000 and 192000"), 400
        if request.mimetype != "application/octet-stream":
            return jsonify(error="expected mono float32 PCM"), 415
        body = request.get_data(cache=False)
        if len(body) % 4 or len(body) < round(.5 * source_rate) * 4 or len(body) > round(predictor.window_sec * source_rate) * 4:
            return jsonify(error="audio length is outside the inference window"), 400
        audio = np.frombuffer(body, dtype="<f4")
        if not np.isfinite(audio).all() or np.abs(audio).max(initial=0) > 1:
            return jsonify(error="PCM samples must be finite and in [-1, 1]"), 400
        if not predictor.lock.acquire(blocking=False):
            return jsonify(error="model is processing another window"), 429
        try:
            return jsonify(predictor.predict(audio.copy(), source_rate))
        except Exception:
            app.logger.exception("inference failed")
            return jsonify(error="inference failed, see server log"), 500
        finally:
            predictor.lock.release()

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-local-path", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--window-sec", type=float, default=3.0)
    parser.add_argument("--min-speech-ms", type=float, default=300)
    parser.add_argument("--silence-dbfs", type=float, default=-60)
    args = parser.parse_args()
    if args.model_local_path and not args.model_local_path.is_dir():
        parser.error(f"model directory not found: {args.model_local_path}")
    device = torch.device("cuda:0" if args.device == "auto" and torch.cuda.is_available() else "cpu" if args.device == "auto" else args.device)
    predictor = Predictor(str(args.model_local_path) if args.model_local_path else None, device, args.window_sec, args.min_speech_ms, args.silence_dbfs)
    create_app(predictor).run(host="127.0.0.1", port=args.port, threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()
