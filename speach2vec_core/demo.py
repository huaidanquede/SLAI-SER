"""Serve emotion2vec+ or a SER checkpoint for the browser demo on loopback."""
from __future__ import annotations

import argparse
from _thread import LockType
from math import gcd
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Protocol

import numpy as np
import torch
from flask import Flask, jsonify, request
from scipy.signal import resample_poly
from werkzeug.exceptions import RequestEntityTooLarge

from src.config import load_config
from src.evidence_extractor import top_evidence_window
from src.model import EmotionClassifier


OFFICIAL_MODEL = "iic/emotion2vec_plus_base"
VAD_MODEL = "iic/speech_fsmn_vad_zh-cn-16k-common-pytorch"
SAMPLE_RATE = 16_000
OFFICIAL_LABELS = (
    "angry", "disgusted", "fearful", "happy", "neutral", "other", "sad", "surprised", "<unk>",
)


class Predictor(Protocol):
    min_window_sec: float
    window_sec: float
    info: dict
    lock: LockType

    def predict(self, audio: np.ndarray, input_rate: int) -> dict: ...


def resample_audio(audio: np.ndarray, input_rate: int) -> np.ndarray:
    if input_rate == SAMPLE_RATE:
        return audio
    factor = gcd(SAMPLE_RATE, input_rate)
    return resample_poly(audio, SAMPLE_RATE // factor, input_rate // factor)


class SpeechGate:
    """Reject low-level or non-speech windows before emotion inference."""

    def __init__(self, settings: dict, window_sec: float):
        from funasr import AutoModel

        silence_dbfs = float(settings.get("silence_dbfs", -60))
        if not -120 <= silence_dbfs < 0:
            raise ValueError("Set demo.silence_dbfs between -120 and 0 dBFS.")
        self.min_rms = 10 ** (silence_dbfs / 20)
        self.min_speech_ms = float(settings.get("min_speech_ms", 300))
        if not 0 < self.min_speech_ms <= window_sec * 1000:
            raise ValueError("Set demo.min_speech_ms between 0 and the window length in milliseconds.")
        self.model = AutoModel(
            model=settings.get("vad_model") or VAD_MODEL,
            hub="ms",
            device="cpu",
            ncpu=4,
            disable_update=True,
        )

    def rejection_status(self, audio: np.ndarray) -> str | None:
        # Remove DC when measuring input level. A constant offset is not sound.
        if float(np.std(audio)) < self.min_rms:
            return "quiet"

        # Each overlapping browser window is an independent, complete utterance.
        (result,) = self.model.generate(input=audio, cache={}, is_final=True, disable_pbar=True)
        duration_ms = audio.size * 1000 / SAMPLE_RATE
        speech_ms = sum(
            max(0, min(end_ms, duration_ms) - max(0, start_ms))
            for start_ms, end_ms in result["value"]
        )
        return "no_speech" if speech_ms < self.min_speech_ms else None


class OfficialPredictor:
    min_window_sec = 0.5

    def __init__(self, settings: dict, device: torch.device, local_path: str | None):
        from funasr import AutoModel

        self.window_sec = float(settings.get("window_sec", 3))
        interval_sec = float(settings.get("update_interval_sec", 1))
        validate_window(self.min_window_sec, self.window_sec, interval_sec)
        self.speech_gate = SpeechGate(settings, self.window_sec)
        self.backend_model = AutoModel(
            model=local_path or OFFICIAL_MODEL,
            hub="ms",
            device=str(device),
            ncpu=4,
            disable_update=True,
        )
        self.info = {
            "classes": list(OFFICIAL_LABELS),
            "multilabel": False,
            "min_window_sec": self.min_window_sec,
            "window_sec": self.window_sec,
            "interval_sec": interval_sec,
            "model": OFFICIAL_MODEL,
            "source": "official",
            "device": str(device),
        }
        self.lock = Lock()

    @torch.inference_mode()
    def predict(self, audio: np.ndarray, input_rate: int) -> dict:
        start = perf_counter()
        audio = resample_audio(audio, input_rate)
        if status := self.speech_gate.rejection_status(audio):
            return {"status": status}
        (result,) = self.backend_model.generate(
            input=audio,
            granularity="utterance",
            extract_embedding=False,
            disable_pbar=True,
        )
        scores = np.asarray(result["scores"], dtype=float)
        labels = [label.rsplit("/", 1)[-1] for label in result["labels"]]
        if (
            len(labels) != len(OFFICIAL_LABELS)
            or set(labels) != set(OFFICIAL_LABELS)
            or scores.shape != (len(labels),)
            or not np.isfinite(scores).all()
            or np.any((scores < 0) | (scores > 1))
            or not np.isclose(scores.sum(), 1.0, atol=0.005)
        ):
            raise RuntimeError("Expected emotion2vec+ class probabilities for the official label set.")
        return {
            "status": "ok",
            "labels": [labels[int(scores.argmax())]],
            "probabilities": dict(zip(labels, scores.tolist())),
            "inference_ms": round((perf_counter() - start) * 1000),
        }


def validate_window(min_sec: float, window_sec: float, interval_sec: float) -> None:
    if not (min_sec <= window_sec <= 10 and 0.1 <= interval_sec <= window_sec):
        raise ValueError(f"Set demo.window_sec to {min_sec}–10 and demo.update_interval_sec to 0.1–window_sec.")


class LivePredictor:
    min_window_sec = 0.25

    def __init__(self, checkpoint_path: Path, settings: dict, device: torch.device, local_path: str | None):
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        config = checkpoint["config"]
        if local_path:
            config["model"]["local_path"] = local_path
        self.classes = checkpoint["classes"]
        self.multilabel = config["labels"]["mode"] == "multi"
        self.threshold = float(checkpoint.get("decision_threshold", 0.5))
        self.sample_rate = int(config["data"]["sample_rate"])
        self.window_sec = min(float(settings.get("window_sec", 3)), float(config["data"]["max_duration_sec"]))
        self.interval_sec = float(settings.get("update_interval_sec", 1))
        if self.sample_rate != SAMPLE_RATE:
            raise ValueError("emotion2vec expects the checkpoint to have been trained at 16 kHz.")
        validate_window(self.min_window_sec, self.window_sec, self.interval_sec)
        self.speech_gate = SpeechGate(settings, self.window_sec)
        self.device = device
        self.model = EmotionClassifier(config, len(self.classes), device=device).to(device).eval()
        self.model.load_state_dict(checkpoint["head_state"])
        self.frame_rate = self.model.encoder.frame_rate_hz
        self.evidence_frames = round(float(config["evidence"]["window_sec"]) * self.frame_rate)
        self.info = {
            "classes": self.classes,
            "multilabel": self.multilabel,
            "min_window_sec": self.min_window_sec,
            "window_sec": self.window_sec,
            "interval_sec": self.interval_sec,
            "model": config["model"]["model_name"],
            "source": "checkpoint",
            "epoch": int(checkpoint["epoch"]),
            "device": str(device),
        }
        self.lock = Lock()

    @torch.inference_mode()
    def predict(self, audio: np.ndarray, input_rate: int) -> dict:
        start = perf_counter()
        audio = resample_audio(audio, input_rate)
        if status := self.speech_gate.rejection_status(audio):
            return {"status": status}

        waveform = torch.from_numpy(audio).unsqueeze(0)  # [1,S]
        lengths = torch.tensor([audio.size])
        hidden, mask = self.model.encoder(waveform, lengths)  # [1,T,D], [1,T]
        logits, weights = self.model.forward_features(hidden.to(self.device), mask.to(self.device))
        probabilities = (logits.sigmoid() if self.multilabel else logits.softmax(dim=-1))[0].cpu()
        if self.multilabel:
            prediction = [label for label, score in zip(self.classes, probabilities) if score >= self.threshold]
        else:
            prediction = [self.classes[int(probabilities.argmax())]]
        attention = weights[0, ~mask[0].to(self.device)].cpu()
        evidence = top_evidence_window(attention, self.evidence_frames, self.frame_rate)
        return {
            "status": "ok",
            "labels": prediction,
            "probabilities": dict(zip(self.classes, probabilities.tolist())),
            "attention": attention.tolist(),
            "frame_rate_hz": self.frame_rate,
            "evidence": evidence,
            "inference_ms": round((perf_counter() - start) * 1000),
        }


def create_app(predictor: Predictor) -> Flask:
    app = Flask(__name__, static_folder="web_demo", static_url_path="/assets")
    max_rate = 192_000
    app.config["MAX_CONTENT_LENGTH"] = round(predictor.window_sec * max_rate) * 4

    @app.get("/")
    def index():
        return app.send_static_file("index.html")

    @app.get("/api/model")
    def model_info():
        return jsonify(predictor.info)

    @app.errorhandler(RequestEntityTooLarge)
    def too_large(_error):
        return jsonify(error="音频片段超过推理窗口。"), 413

    @app.post("/api/predict")
    def predict():
        sample_rate = request.args.get("sample_rate", type=int)
        if sample_rate is None or not 8000 <= sample_rate <= max_rate:
            return jsonify(error="采样率必须在 8000 到 192000 Hz 之间。"), 400
        if request.mimetype != "application/octet-stream":
            return jsonify(error="音频须为单声道 float32 PCM。"), 415
        body = request.get_data(cache=False)
        min_samples = round(predictor.min_window_sec * sample_rate)
        max_samples = round(predictor.window_sec * sample_rate)
        if len(body) % 4 or not min_samples * 4 <= len(body) <= max_samples * 4:
            return jsonify(error="音频片段长度无效。"), 400
        audio = np.frombuffer(body, dtype="<f4")
        if not np.isfinite(audio).all() or np.abs(audio).max() > 1.0:
            return jsonify(error="PCM 音频样本必须在 [-1, 1] 内。"), 400
        if not predictor.lock.acquire(blocking=False):
            return jsonify(error="模型正在处理上一段音频。"), 429
        try:
            return jsonify(predictor.predict(audio.copy(), sample_rate))
        except Exception:
            app.logger.exception("SER inference failed")
            return jsonify(error="模型推理失败，请查看服务器日志。"), 500
        finally:
            predictor.lock.release()

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/mer_caption_base.yaml")
    parser.add_argument("--checkpoint", type=Path, help="Use a trained SER checkpoint instead of official emotion2vec+")
    parser.add_argument("--model-local-path", type=Path, help="Load the selected pretrained model from a local directory")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.checkpoint is not None and not args.checkpoint.is_file():
        parser.error(f"checkpoint not found: {args.checkpoint}")
    if args.model_local_path is not None and not args.model_local_path.is_dir():
        parser.error(f"model directory not found: {args.model_local_path}")
    device = torch.device(
        ("cuda:0" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    settings = config.get("demo", {})
    local_path = str(args.model_local_path.resolve()) if args.model_local_path else None
    predictor: Predictor
    if args.checkpoint is None:
        predictor = OfficialPredictor(settings, device, local_path)
    else:
        predictor = LivePredictor(args.checkpoint, settings, device, local_path)
    create_app(predictor).run(host="127.0.0.1", port=args.port, threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()
