"""Plot objective acoustic contours (Waveform, RMS dB, Pitch F0 Hz) for same-sentence groups.

Provides visual acoustic proof for Section 6.3 (same text, 6 different emotions by same actor)
and Section 6.4 (acoustic evidence verification).
"""

from __future__ import annotations

from pathlib import Path

import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from extract_acoustics import CREMAD_SENTENCES

EMOTION_ORDER = ["anger", "happy", "fear", "disgust", "neutral", "sad"]
EMOTION_COLORS = {
    "anger": "#DC2626",
    "happy": "#F59E0B",
    "fear": "#7C3AED",
    "disgust": "#059669",
    "neutral": "#475569",
    "sad": "#2563EB",
}


def plot_group_acoustics(group_id: str, gdf: pd.DataFrame, data_dir: Path, out_path: Path):
    gdf = gdf.set_index("emotion").loc[EMOTION_ORDER].reset_index()
    actor = gdf["actor_id"].iloc[0]
    sex = gdf["sex"].iloc[0]
    sent_id = gdf["sentence_id"].iloc[0]
    sent_txt = CREMAD_SENTENCES.get(sent_id, sent_id)

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 6.8), dpi=200)
    axes = axes.flatten()

    for idx, (_, row) in enumerate(gdf.iterrows()):
        ax = axes[idx]
        emo = row["emotion"]
        sid = row["sample_id"]
        wav_path = data_dir / row["audio_path"]
        y, sr = librosa.load(wav_path, sr=16000, mono=True)
        t_wav = np.arange(len(y)) / sr

        hop = 160
        rms = librosa.feature.rms(y=y, frame_length=400, hop_length=hop)[0]
        rms_db = librosa.amplitude_to_db(np.maximum(rms, 1e-5), ref=1.0)
        f0, _, _ = librosa.pyin(y, fmin=65.0, fmax=520.0, sr=sr, frame_length=1024, hop_length=hop)
        t_frm = np.arange(len(rms_db)) * hop / sr

        # Plot normalized waveform background + F0 on primary axis, RMS dB on twin axis
        ax.plot(t_wav, y / (np.max(np.abs(y)) + 1e-6) * 80 + 250, color="#CBD5E1", linewidth=0.5, alpha=0.6)
        ax.plot(t_frm[: len(f0)], f0, color=EMOTION_COLORS[emo], linewidth=2.2, label="Pitch F0 (Hz)")
        ax.set_ylim(60, 500)
        ax.set_xlim(0, max(t_wav[-1], 1.5))
        ax.set_ylabel("F0 (Hz)", fontsize=9, color=EMOTION_COLORS[emo])
        ax.set_xlabel("Time (s)", fontsize=9)
        ax.grid(True, linestyle="--", alpha=0.3)

        ax2 = ax.twinx()
        ax2.plot(t_frm, rms_db, color="#334155", linestyle="--", linewidth=1.1, alpha=0.75, label="RMS (dB)")
        ax2.set_ylim(-65, -2)
        if idx % 3 == 2:
            ax2.set_ylabel("RMS Loudness (dB)", fontsize=8.5, color="#334155")
        else:
            ax2.set_yticklabels([])

        q_pred = row.get("qwen2.5_omni_7b_pred", "-")
        m_pred = row.get("minicpm_o_2.6_pred", "-")
        q_mark = "OK" if q_pred == emo else f"ERR->{q_pred}"
        m_mark = "OK" if m_pred == emo else f"ERR->{m_pred}"
        ax.set_title(
            f"{sid} | True: {emo.upper()} (F0={row['f0_mean_hz']:.0f}Hz, RMS={row['rms_mean_db']:.1f}dB)\n"
            f"Qwen2.5-Omni: {q_mark} | MiniCPM-o: {m_mark}",
            fontsize=9.2,
            fontweight="bold",
        )

    fig.suptitle(
        f"Same-Sentence Acoustic & Prediction Comparison — {group_id} (Actor {actor}, {sex}, \"{sent_txt}\")",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=Path(__file__).resolve().parents[1] / "results")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    data_dir = root / "data" / "cremad_eval_120_balanced"
    tables_dir = args.results_dir / "tables"
    figures_dir = args.results_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    groups_df = pd.read_csv(tables_dir / "same_sentence_groups_comparison.csv")
    for gid, gdf in groups_df.groupby("group_id"):
        plot_group_acoustics(str(gid), gdf, data_dir, figures_dir / f"same_sentence_{gid}.png")
        print(f"Saved same_sentence_{gid}.png")


if __name__ == "__main__":
    main()
