"""Extract objective acoustic features for the 120 CREMA-D evaluation clips.

Used to ground acoustic evidence auditing (Section 6.4) and error/group case studies
(Section 6.3) in measurable prosodic cues: pitch (F0), loudness (RMS dB), rhythm/rate,
pauses, and spectral voice quality, normalized within speaker sex (Male / Female).
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

CREMAD_SENTENCES = {
    "IEO": "It's eleven o'clock.",
    "TIE": "That is exactly what happened.",
    "IOM": "I'm on my way to the meeting.",
    "IWW": "I wonder what this is about.",
    "TAI": "The airplane is almost full.",
    "MTI": "Maybe tomorrow it will be cold.",
    "IWL": "I would like a new alarm clock.",
    "ITH": "I think I have a doctor's appointment.",
    "DFA": "Don't forget a jacket.",
    "ITS": "I think I've seen this before.",
    "TSI": "The surface is slick.",
    "WSI": "We'll stop in a couple of minutes.",
}


def analyze_clip(wav_path: Path) -> dict:
    y, sr = librosa.load(wav_path, sr=16000, mono=True)
    duration = len(y) / sr

    # Frame-level RMS energy (hop=160 -> 10ms)
    hop = 160
    rms = librosa.feature.rms(y=y, frame_length=400, hop_length=hop)[0]
    rms_db = librosa.amplitude_to_db(np.maximum(rms, 1e-7), ref=1.0)

    # Trim leading/trailing silence at -42 dB below peak or adaptive threshold
    peak_db = float(np.max(rms_db))
    active_thresh_db = max(peak_db - 28.0, float(np.percentile(rms_db, 20)) + 3.0)
    active_mask = rms_db > active_thresh_db

    if np.any(active_mask):
        idx = np.where(active_mask)[0]
        start_f, end_f = int(idx[0]), int(idx[-1])
        speech_span_s = max((end_f - start_f + 1) * hop / sr, 0.05)
        interior_mask = active_mask[start_f : end_f + 1]
        active_rms_db = rms_db[active_mask]
        mean_db = float(np.mean(active_rms_db))
        std_db = float(np.std(active_rms_db))
        dyn_range_db = float(np.percentile(active_rms_db, 95) - np.percentile(active_rms_db, 10))

        # Internal pauses >= 120 ms (12 frames)
        pause_count = 0
        pause_total_s = 0.0
        run = 0
        for val in interior_mask:
            if not val:
                run += 1
            else:
                if run >= 12:
                    pause_count += 1
                    pause_total_s += run * hop / sr
                run = 0
    else:
        speech_span_s = duration
        mean_db = float(np.mean(rms_db))
        std_db = float(np.std(rms_db))
        dyn_range_db = 0.0
        pause_count = 0
        pause_total_s = 0.0

    # Syllable-rate proxy via smoothed energy envelope peaks inside active speech
    env = np.convolve(rms, np.ones(5) / 5.0, mode="same")
    prom = max(float(np.max(env)) * 0.12, 1e-4)
    peaks, _ = find_peaks(env, distance=8, prominence=prom)  # >= 80ms apart
    syllable_rate = float(len(peaks) / max(speech_span_s, 0.2))

    # Fundamental frequency (F0) via pYIN
    f0, voiced_flag, _ = librosa.pyin(
        y,
        fmin=60.0,
        fmax=550.0,
        sr=sr,
        frame_length=1024,
        hop_length=hop,
    )
    voiced_f0 = f0[~np.isnan(f0)]
    if len(voiced_f0) >= 3:
        f0_mean = float(np.mean(voiced_f0))
        f0_std = float(np.std(voiced_f0))
        f0_min = float(np.percentile(voiced_f0, 5))
        f0_max = float(np.percentile(voiced_f0, 95))
        f0_range_st = float(12.0 * math.log2(max(f0_max, 1.0) / max(f0_min, 1.0)))
        # Pitch slope (rising vs falling intonation across utterance)
        t_idx = np.linspace(0.0, 1.0, len(voiced_f0))
        f0_slope = float(np.polyfit(t_idx, voiced_f0, 1)[0])
        # Frame-to-frame F0 jitter proxy (%)
        f0_jitter_pct = float(np.mean(np.abs(np.diff(voiced_f0))) / max(f0_mean, 1.0) * 100.0)
        voiced_ratio = float(len(voiced_f0) / len(f0))
    else:
        f0_mean = f0_std = f0_min = f0_max = f0_range_st = f0_slope = f0_jitter_pct = 0.0
        voiced_ratio = 0.0

    # Spectral centroid & flatness (brightness / harshness / breathiness cues)
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr, hop_length=hop)[0]
    flatness = librosa.feature.spectral_flatness(y=y, hop_length=hop)[0]
    spec_centroid_hz = float(np.mean(centroid[active_mask])) if np.any(active_mask) else float(np.mean(centroid))
    spec_flatness = float(np.mean(flatness[active_mask])) if np.any(active_mask) else float(np.mean(flatness))

    return {
        "speech_span_s": round(speech_span_s, 3),
        "rms_mean_db": round(mean_db, 2),
        "rms_peak_db": round(peak_db, 2),
        "rms_std_db": round(std_db, 2),
        "dyn_range_db": round(dyn_range_db, 2),
        "f0_mean_hz": round(f0_mean, 1),
        "f0_std_hz": round(f0_std, 1),
        "f0_p05_hz": round(f0_min, 1),
        "f0_p95_hz": round(f0_max, 1),
        "f0_range_semitones": round(f0_range_st, 2),
        "f0_slope_hz": round(f0_slope, 1),
        "f0_jitter_pct": round(f0_jitter_pct, 2),
        "voiced_ratio": round(voiced_ratio, 3),
        "syllable_rate_hz": round(syllable_rate, 2),
        "pause_count": int(pause_count),
        "pause_total_s": round(pause_total_s, 3),
        "spec_centroid_hz": round(spec_centroid_hz, 1),
        "spec_flatness": round(spec_flatness, 4),
    }


def main():
    root = Path(__file__).resolve().parents[1]
    data_dir = root / "data" / "cremad_eval_120_balanced"
    out_dir = root / "results" / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)

    ref_df = pd.read_csv(data_dir / "reference.csv")
    rows = []
    for _, row in ref_df.iterrows():
        feats = analyze_clip(data_dir / row["audio_path"])
        rows.append(
            {
                "sample_id": row["sample_id"],
                "emotion": row["emotion"],
                "intensity": row["intensity"],
                "sex": row["sex"],
                "actor_id": row["actor_id"],
                "sentence_id": row["sentence_id"],
                "sentence_text": CREMAD_SENTENCES.get(row["sentence_id"], ""),
                "duration_seconds": round(float(row["duration_seconds"]), 3),
                **feats,
            }
        )

    df = pd.DataFrame(rows)
    # Compute within-sex z-scores for F0, loudness, and speech rate
    for col in ["f0_mean_hz", "f0_range_semitones", "rms_mean_db", "syllable_rate_hz", "spec_centroid_hz"]:
        df[f"{col}_sex_z"] = df.groupby("sex")[col].transform(
            lambda s: ((s - s.mean()) / s.std(ddof=0)).round(2)
        )

    out_path = out_dir / "acoustic_features_120.csv"
    df.to_csv(out_path, index=False)
    print(f"Saved acoustic features for {len(df)} clips to {out_path}")
    print(df.groupby("emotion")[["f0_mean_hz_sex_z", "f0_range_semitones", "rms_mean_db_sex_z", "syllable_rate_hz", "pause_count"]].mean().round(2))


if __name__ == "__main__":
    main()
