"""Locate high-attention audio intervals and export audition clips."""
from __future__ import annotations

from math import gcd
from pathlib import Path

import soundfile as sf
import torch
from scipy.signal import resample_poly


def top_evidence_window(frame_weights: torch.Tensor, window_frames: int = 75, frame_rate: float = 50.0,
                        valid_frames: int | None = None) -> dict[str, float]:
    weights = frame_weights.detach().float().flatten().cpu()
    if valid_frames is not None:
        weights = weights[:valid_frames]
    count = weights.numel()
    if count == 0:
        return {"start_sec": 0.0, "end_sec": 0.0, "attention_mass": 0.0}
    width = min(max(1, int(window_frames)), count)
    sums = torch.nn.functional.conv1d(weights.view(1, 1, -1), torch.ones(1, 1, width)).flatten()
    start = int(torch.argmax(sums))
    return {
        "start_sec": round(start / frame_rate, 4),
        "end_sec": round((start + width) / frame_rate, 4),
        "attention_mass": float(sums[start].item()),
    }


def export_audio_clip(audio_path: str | Path, output_path: str | Path, start_sec: float, end_sec: float,
                      sample_rate: int = 16000) -> None:
    with sf.SoundFile(audio_path) as audio:
        actual_rate = audio.samplerate
        start = max(0, min(len(audio) - 1, round(start_sec * actual_rate)))
        end = min(len(audio), max(start + 1, round(end_sec * actual_rate)))
        audio.seek(start)
        samples = audio.read(end - start, dtype="float32", always_2d=True).mean(axis=1)
    if actual_rate != sample_rate:
        divisor = gcd(sample_rate, actual_rate)
        samples = resample_poly(samples, sample_rate // divisor, actual_rate // divisor)
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(target), samples, sample_rate, subtype="PCM_16")
