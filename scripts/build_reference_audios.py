"""Construct zero-shot reference audio baselines for Prosody-Contrastive Decoding (Scheme 2).

Strictly zero-shot & label-free (uses ONLY the input audio waveform from inference.jsonl):
1. `silent/`: Low-floor (-65 dBFS) matched-duration silent/room-tone WAVs (`x_silent`) to measure
   and subtract each model's unconditional language/prompt prior over the 6 emotion labels.
2. `flat/`: TD-PSOLA prosody-flattened + RMS-leveled WAVs (`x_flat`) that preserve the exact spoken
   English words and vocal-tract formants while flattening F0 contour to a constant monotone pitch
   and normalizing frame-level loudness fluctuations to -28 dBFS.
"""

from __future__ import annotations

import json
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf


def td_psola_flatten_and_level(y: np.ndarray, sr: int = 16000) -> np.ndarray:
    """Flatten F0 contour via TD-PSOLA and level active-speech RMS envelope."""
    if len(y) < sr // 10:
        return y.copy()

    hop = 160  # 10 ms
    f0, voiced_flag, _ = librosa.pyin(
        y, fmin=65.0, fmax=520.0, sr=sr, frame_length=1024, hop_length=hop
    )
    voiced_vals = f0[~np.isnan(f0)]
    if len(voiced_vals) < 4:
        # Unvoiced / very breathy clip: just level RMS energy
        return _level_rms(y, sr)

    # Zero-shot target monotone F0 from lower-quartile modal floor (clamped to neutral 115..195 Hz)
    f_target = float(np.clip(np.percentile(voiced_vals, 25), 115.0, 195.0))
    p_target = int(round(sr / f_target))

    # Interpolate local pitch period across frames for smooth mark placement
    n_frames = len(f0)
    f0_interp = np.where(np.isnan(f0), f_target, f0)
    voiced_mask = ~np.isnan(f0)

    # 1. Analysis pitch marks t_a
    t_a = []
    v_a = []
    pos = int(round(sr / f0_interp[0]))
    n_samples = len(y)
    while pos < n_samples - p_target * 2:
        frm = min(pos // hop, n_frames - 1)
        is_v = bool(voiced_mask[frm])
        period = int(round(sr / float(np.clip(f0_interp[frm], 65.0, 520.0)))) if is_v else p_target
        period = max(30, min(period, 300))

        if is_v:
            # Snap to local positive peak within +-period//3 to maintain phase coherence
            half = max(period // 3, 4)
            lo = max(0, pos - half)
            hi = min(n_samples, pos + half + 1)
            peak_idx = lo + int(np.argmax(y[lo:hi]))
            t_a.append((peak_idx, period))
            v_a.append(True)
            pos = peak_idx + period
        else:
            t_a.append((pos, p_target))
            v_a.append(False)
            pos += p_target

    if len(t_a) < 4:
        return _level_rms(y, sr)

    marks_pos = np.array([m[0] for m in t_a], dtype=np.int64)
    marks_per = np.array([m[1] for m in t_a], dtype=np.int64)
    marks_v = np.array(v_a, dtype=bool)

    # 2. Synthesis marks t_s spaced uniformly at p_target across the entire duration
    y_out = np.zeros(n_samples, dtype=np.float64)
    win_sum = np.zeros(n_samples, dtype=np.float64)

    s_pos = marks_pos[0]
    while s_pos < n_samples - p_target:
        # Nearest analysis mark in time
        k = int(np.searchsorted(marks_pos, s_pos))
        if k >= len(marks_pos):
            k = len(marks_pos) - 1
        elif k > 0 and abs(marks_pos[k - 1] - s_pos) < abs(marks_pos[k] - s_pos):
            k = k - 1

        a_center = int(marks_pos[k])
        a_per = int(marks_per[k])
        # Grain half-width = synthesis period for clean monotone spacing, or analysis period if unvoiced
        half_w = p_target if marks_v[k] else a_per
        half_w = max(32, min(half_w, a_center, n_samples - a_center - 1, s_pos, n_samples - s_pos - 1))
        if half_w >= 16:
            w = np.hanning(2 * half_w + 1)
            grain = y[a_center - half_w : a_center + half_w + 1] * w
            y_out[s_pos - half_w : s_pos + half_w + 1] += grain
            win_sum[s_pos - half_w : s_pos + half_w + 1] += w
        s_pos += p_target

    valid = win_sum > 1e-4
    y_flat = np.zeros_like(y_out)
    y_flat[valid] = y_out[valid] / win_sum[valid]
    y_flat[~valid] = y[~valid]
    return _level_rms(y_flat.astype(np.float32), sr)


def _level_rms(y: np.ndarray, sr: int = 16000, target_dbfs: float = -26.0) -> np.ndarray:
    """Smoothly compress frame-level active speech dynamic range toward constant conversational loudness."""
    hop = 160
    rms = librosa.feature.rms(y=y, frame_length=640, hop_length=hop)[0]
    peak = float(np.max(rms))
    if peak < 1e-5:
        return y
    thresh = max(peak * 0.08, 1e-4)
    target_amp = 10.0 ** (target_dbfs / 20.0)

    # Smooth frame gain: pull active frames 75% toward target_amp while leaving silence untouched
    gains = np.ones_like(rms, dtype=np.float32)
    active = rms > thresh
    gains[active] = (target_amp / np.maximum(rms[active], 1e-4)) ** 0.75
    gains = np.clip(gains, 0.15, 6.0)
    # Smooth gain curve across 7 frames (~70 ms) to avoid amplitude-modulation artifacts
    gains_smooth = np.convolve(gains, np.ones(7) / 7.0, mode="same")
    sample_gains = np.interp(np.arange(len(y)), np.arange(len(gains_smooth)) * hop, gains_smooth)
    y_leveled = np.clip(y * sample_gains, -0.95, 0.95).astype(np.float32)
    return y_leveled


def main():
    root = Path(__file__).resolve().parents[1]
    data_dir = root / "data" / "cremad_eval_120_balanced"
    ref_audio_root = root / "results_v3" / "ref_audio"
    silent_dir = ref_audio_root / "silent"
    flat_dir = ref_audio_root / "flat"
    silent_dir.mkdir(parents=True, exist_ok=True)
    flat_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(20261128)
    items = [json.loads(l) for l in (data_dir / "inference.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    sr = 16000
    for idx, item in enumerate(items, 1):
        sid = item["sample_id"]
        y, _ = librosa.load(data_dir / item["audio_path"], sr=sr, mono=True)
        # 1. Silent room-tone baseline (-68 dBFS dither so mel-spectrogram log doesn't hit -inf)
        y_silent = (rng.normal(0.0, 10.0 ** (-68.0 / 20.0), size=len(y))).astype(np.float32)
        sf.write(silent_dir / f"{sid}.wav", y_silent, sr)

        # 2. Prosody-flattened twin (same words, flattened F0 & leveled RMS)
        y_flat = td_psola_flatten_and_level(y, sr=sr)
        sf.write(flat_dir / f"{sid}.wav", y_flat, sr)

    print(f"Generated 120 silent WAVs in {silent_dir} and 120 prosody-flattened WAVs in {flat_dir}")


if __name__ == "__main__":
    main()
