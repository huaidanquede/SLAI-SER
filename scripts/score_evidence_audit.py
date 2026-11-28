"""Audit and score the 24-clip acoustic evidence subset (Section 6.4 of 任务书.md).

Scores each model's acoustic evidence on the 24 balanced audit clips using the 3-level rubric:
- 0 (不符 / Contradicts): Acoustic description contradicts measured/audible prosody or fails to capture salient opposing cues.
- 1 (笼统 / Vague-Generic): Stereotyped/template phrasing that broadly/partially overlaps without clip-specific precision.
- 2 (具体且吻合 / Specific & Grounded): Identifies concrete audible cues (pitch, loudness, rate, shakiness/forcefulness) matching the signal.

Also generates `evidence_quality_comparison.png` and `prediction_and_confidence_distribution.png`.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

EMOTIONS = ["anger", "disgust", "fear", "happy", "neutral", "sad"]

# Clip-by-clip audit grounded in acoustic_features_120.csv + waveform/prosody inspection:
# Format: sample_id -> (qwen_score, qwen_note, minicpm_score, minicpm_note)
AUDIT_SCORES: dict[str, tuple[int, str, int, str]] = {
    # ANGER (4)
    "s035": (
        1,
        "检测到女性高基频 (377.1Hz, +1.52z)，但套用兴奋模板声称语速快，实际语速中等 (2.88Hz, -0.02z) 且含2处停顿",
        0,
        "声称音高音量正常，与实测显著偏高基频 (377.1Hz, +1.52z) 及 22.2dB 动态范围不符",
    ),
    "s063": (
        0,
        "套用中性模板称音高音量无变化，忽略了女性高基频 (347.4Hz, +1.21z) 与较大音量 (-24.0dB, +1.27z)",
        0,
        "声称音高与音量正常平稳，与实测高基频 (+1.21z) 和强响度 (+1.27z) 明显不符",
    ),
    "s002": (
        2,
        "虽情绪词输出 'angry' 触发闭集格式违规，但声学描述准确指出极高音高 (339.3Hz, +2.17z) 与高响度 (-12.8dB, +2.14z)",
        2,
        "虽情绪词输出 'angry' 触发闭集违规，但准确捕捉到高响度有力发声 (-12.8dB, +2.14z) 与抬升基频 (339.3Hz, +2.17z)",
    ),
    "s049": (
        1,
        "部分捕捉到音高偏高 (191.4Hz, +0.54z, 斜率+40.7Hz) 与稍快节奏 (+0.35z)，但直接套用兴奋模板导致误判 happy",
        0,
        "声称音高音量平稳适中，忽略了响度偏强 (-23.4dB, +0.88z) 与愤怒紧绷发声",
    ),
    # DISGUST (4)
    "s013": (
        0,
        "套用平稳模板，实际为极低音量 (-37.5dB, -0.80z)、气声/气泡音严重且含5处停顿 (1.17s)、极慢语速 (0.90Hz, -1.87z)",
        0,
        "声称声音平稳无变化，完全漏掉极慢断续节奏 (-1.87z, 5次停顿) 与低沉气声特质",
    ),
    "s005": (
        0,
        "套用平稳模板称语速正常，实际拉长且含6处停顿共1.13s、语速极慢 (1.76Hz, -1.19z)、音高大幅下倾 (-103.1Hz)",
        0,
        "声称平静稳定无音高变化，与 8.54 半音音高跨度、下倾语调及 6 处停顿不符",
    ),
    "s041": (
        0,
        "套用平稳无起伏模板，忽略了高强度厌恶中的动态响度起伏 (21.8dB) 与偏慢重音拖长语速 (2.25Hz, -0.68z)",
        0,
        "声称单调平稳，与 21.8dB 动态范围及厌恶重音停顿表达不符",
    ),
    "s031": (
        0,
        "套用平稳模板，忽略了低沉基频 (98.4Hz)、极低响度 (-37.6dB, -0.82z) 及 3 处句内停顿 (0.85s)",
        1,
        "描述音调低缓尚沾边 (F0=98.4Hz)，但笼统归为平静中性语速适中，未识别厌恶低沉音质与停顿",
    ),
    # FEAR (4)
    "s073": (
        0,
        "套用语速平稳模板，实际为低响度 (-36.0dB, -0.63z)、明显迟疑停顿 (2处共0.73s) 与慢语速 (1.23Hz, -1.56z)",
        0,
        "泛称中性无变化，忽略了低声迟疑与显著慢速停顿 (-1.56z)",
    ),
    "s008": (
        0,
        "套用平稳模板，与实测男性高基频 (265.4Hz, +1.36z) 及高音量 (-19.8dB, +1.31z) 完全相反",
        2,
        "虽标签写为 'angry' 违规，但声学证据准确指出音高抬升 (265.4Hz, +1.36z) 与强力紧绷发声 (-19.8dB, +1.31z)",
    ),
    "s017": (
        2,
        "预测正确且准确指出女性高音高 (305.1Hz, +0.77z) 与恐惧急促颤抖感 (动态范围 22.1dB)",
        0,
        "声称音高音量正常，漏检了高强度恐惧的偏高基频 (305.1Hz, +0.77z) 与急促动态起伏",
    ),
    "s106": (
        0,
        "套用平稳模板，忽略了女性偏高音高 (302.3Hz, +0.74z)、较高响度 (-24.0dB, +1.27z) 与 0.70s 停顿",
        0,
        "声称音高音量正常且节奏平稳，与 +1.27z 较强响度及句内明显停顿 (0.70s) 不符",
    ),
    # HAPPY (4)
    "s043": (
        1,
        "预测 happy 正确且捕捉到高音高 (340.7Hz, +1.14z)，但后半句套用 'fast rhythm' 模板（实际语速偏慢 2.44Hz, -0.48z）",
        0,
        "声称音高无显著偏离，忽略了明显上扬的女性高基频 (340.7Hz, +1.14z)",
    ),
    "s010": (
        0,
        "套用无起伏慢模板，与实测 18.6 半音宽音域、极快音节语速 (5.88Hz, +2.82z) 及偏强音量 (+0.73z) 严重不符",
        0,
        "声称音高平稳语调中性，完全漏掉 18.6 半音大幅音高跳跃与极快语速 (+2.82z)",
    ),
    "s075": (
        0,
        "套用无变化模板，与实测 21.5 半音大跨度上扬语调 (斜率+145.3Hz) 及高响度 (-18.3dB, +1.49z) 完全相反",
        0,
        "声称音高和音量正常，完全忽略高强度高兴的 +1.49z 强响度与 21.5 半音音高起伏",
    ),
    "s042": (
        1,
        "该 Unspecified 样本整体幅度较小 (dyn=10.7dB)，但仍具 8.25 半音起伏与稍快节奏 (+0.43z)，模板描述过于笼统",
        1,
        "部分符合中等响度特征，但笼统套用无节奏音高变化模板，忽略了轻快上扬音质",
    ),
    # SAD (4)
    "s057": (
        0,
        "套用音量语速平稳模板，与实测极弱音量 (-41.1dB, -1.25z)、极慢语速 (1.41Hz, -1.56z) 及 4 处停顿 (1.31s) 矛盾",
        0,
        "声称语速适中音调平静，忽略了极轻微弱音量 (-1.25z) 与长达 1.31s 的断续停顿",
    ),
    "s030": (
        0,
        "套用语速正常无停顿模板，实际极度低弱 (-39.6dB, -1.03z) 且含多达 9 处断续停顿 (共1.59s，语速 -0.86z)",
        0,
        "声称音量正常语速平稳，与 -1.03z 弱音量和密集抽泣式停顿完全不符",
    ),
    "s012": (
        2,
        "预测 sad 正确，准确指出低沉压抑音调/气泡音与缓慢节奏 (语速 2.03Hz [-0.80z]，音量 -41.1dB [-1.24z]，停顿1.0s)",
        0,
        "声称平静平稳、语速适中，与极弱音量 (-41.1dB) 和慢速停顿严重不符",
    ),
    "s026": (
        0,
        "严重幻觉：声称高音高且颤抖并误判 fear，实际为极弱音量 (-40.1dB, -1.11z)、极低沉气泡音男声悲伤语调",
        2,
        "预测 sad 正确，准确描述出低沉音高与哀伤缓慢语调特征 (音量 -40.1dB, 低频压抑音质)",
    ),
    # NEUTRAL (4)
    "s039": (
        1,
        "预测 neutral 正确，但系高频复用的通用模板；虽匹配较低响度，却忽略句末 11.9 半音自然降调，属笼统套话",
        1,
        "预测正确但采用通用 'Monotone speech' 套话，笼统概括平稳感而未体现真实语调细节",
    ),
    "s059": (
        1,
        "预测正确且窄音域 (2.98半音) 相符，但直接复用全集出现83次的固定模板，且漏掉句中 0.72s 明显停顿与慢语速 (-1.37z)",
        1,
        "预测正确且符合窄音域中等偏低响度，但属泛化套话，未提及慢速与明显停顿",
    ),
    "s004": (
        1,
        "预测正确，但对长达 4.77s、含 5 处停顿 (1.40s) 及 11.1 半音起伏的长句仍输出完全相同的无变化模板，属典型笼统解释",
        1,
        "预测正确，但泛称平静与中等语速，未反映 5 处停顿的慢节奏特征，属笼统描述",
    ),
    "s062": (
        1,
        "预测正确，音高响度确属中等偏低范围 (-0.39z, -0.53z)，但完全复用固定套话且忽略 0.61s 停顿，定为1分笼统",
        1,
        "预测正确，泛称音高音量正常语速平稳，属缺乏具体声学细节的通用模板描述",
    ),
}


def main():
    root = Path(__file__).resolve().parents[1]
    tables_dir = root / "results" / "tables"
    figures_dir = root / "results" / "figures"
    pred_dir = root / "results" / "predictions"
    figures_dir.mkdir(parents=True, exist_ok=True)

    merged = pd.read_csv(tables_dir / "evidence_audit_24_merged.csv")
    long_rows = []
    for _, row in merged.iterrows():
        sid = row["sample_id"]
        q_score, q_note, m_score, m_note = AUDIT_SCORES[sid]
        ac_summary = (
            f"F0={row['f0_mean_hz']:.1f}Hz (z={row['f0_mean_hz_sex_z']:+.2f}, range={row['f0_range_semitones']:.1f}st), "
            f"RMS={row['rms_mean_db']:.1f}dB (z={row['rms_mean_db_sex_z']:+.2f}), "
            f"Rate={row['syllable_rate_hz']:.2f}Hz (z={row['syllable_rate_hz_sex_z']:+.2f}), "
            f"Pauses={int(row['pause_count'])} ({row['pause_total_s']:.2f}s)"
        )
        long_rows.append(
            {
                "sample_id": sid,
                "true_emotion": row["emotion"],
                "intensity": row["intensity"],
                "sex": row["sex"],
                "sentence_id": row["sentence_id"],
                "acoustic_measurements": ac_summary,
                "model": "Qwen2.5-Omni-7B",
                "pred_emotion": row["qwen2.5_omni_7b_pred"],
                "pred_correct": bool(row["qwen2.5_omni_7b_correct"]),
                "valid_json": bool(row["qwen2.5_omni_7b_valid"]),
                "evidence": row["qwen2.5_omni_7b_evidence"],
                "evidence_score": q_score,
                "audit_rationale": q_note,
            }
        )
        long_rows.append(
            {
                "sample_id": sid,
                "true_emotion": row["emotion"],
                "intensity": row["intensity"],
                "sex": row["sex"],
                "sentence_id": row["sentence_id"],
                "acoustic_measurements": ac_summary,
                "model": "MiniCPM-o 2.6",
                "pred_emotion": row["minicpm_o_2.6_pred"],
                "pred_correct": bool(row["minicpm_o_2.6_correct"]),
                "valid_json": bool(row["minicpm_o_2.6_valid"]),
                "evidence": row["minicpm_o_2.6_evidence"],
                "evidence_score": m_score,
                "audit_rationale": m_note,
            }
        )

    audit_long_df = pd.DataFrame(long_rows)
    audit_long_df.to_csv(tables_dir / "evidence_audit_24_scored.csv", index=False)

    # Summary statistics per model
    summary_rows = []
    for mname, mdf in audit_long_df.groupby("model", sort=False):
        c0 = int((mdf["evidence_score"] == 0).sum())
        c1 = int((mdf["evidence_score"] == 1).sum())
        c2 = int((mdf["evidence_score"] == 2).sum())
        corr_df = mdf[mdf["pred_correct"]]
        wrong_df = mdf[~mdf["pred_correct"]]
        right_but_vague = int((corr_df["evidence_score"] <= 1).sum())
        wrong_but_grounded = int((wrong_df["evidence_score"] == 2).sum())
        summary_rows.append(
            {
                "model": mname,
                "audited_clips": len(mdf),
                "score_0_contradicts": c0,
                "score_1_vague": c1,
                "score_2_specific_match": c2,
                "score_0_rate": round(c0 / len(mdf), 4),
                "score_1_rate": round(c1 / len(mdf), 4),
                "score_2_rate": round(c2 / len(mdf), 4),
                "mean_score_out_of_2": round(float(mdf["evidence_score"].mean()), 4),
                "audit_subset_correct_preds": len(corr_df),
                "correct_pred_but_vague_or_wrong_evidence": right_but_vague,
                "wrong_or_invalid_pred_but_score2_evidence": wrong_but_grounded,
            }
        )
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(tables_dir / "evidence_audit_summary.csv", index=False)
    print(summary_df.to_string(index=False))

    # Plot 1: Acoustic Evidence Quality Chart (Section 6.4 & 6.5)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.1), dpi=200, gridspec_kw={"width_ratios": [1.15, 1.45]})
    models = ["Qwen2.5-Omni-7B", "MiniCPM-o 2.6"]
    s0 = [int(summary_df.loc[summary_df["model"] == m, "score_0_contradicts"].iloc[0]) for m in models]
    s1 = [int(summary_df.loc[summary_df["model"] == m, "score_1_vague"].iloc[0]) for m in models]
    s2 = [int(summary_df.loc[summary_df["model"] == m, "score_2_specific_match"].iloc[0]) for m in models]
    means = [float(summary_df.loc[summary_df["model"] == m, "mean_score_out_of_2"].iloc[0]) for m in models]

    x = np.arange(len(models))
    w = 0.48
    p0 = ax1.bar(x, s0, w, label="0 = Contradicts / Missed Salient Cues", color="#EF4444", alpha=0.9)
    p1 = ax1.bar(x, s1, w, bottom=s0, label="1 = Vague / Generic Template", color="#F59E0B", alpha=0.9)
    p2 = ax1.bar(x, s2, w, bottom=np.array(s0) + np.array(s1), label="2 = Specific & Audibly Grounded", color="#10B981", alpha=0.9)

    for i in range(len(models)):
        if s0[i] > 0:
            ax1.text(x[i], s0[i] / 2, f"{s0[i]} ({s0[i]/24*100:.0f}%)", ha="center", va="center", color="white", fontweight="bold", fontsize=9.5)
        if s1[i] > 0:
            ax1.text(x[i], s0[i] + s1[i] / 2, f"{s1[i]} ({s1[i]/24*100:.0f}%)", ha="center", va="center", color="#1E293B", fontweight="bold", fontsize=9.5)
        if s2[i] > 0:
            ax1.text(x[i], s0[i] + s1[i] + s2[i] / 2, f"{s2[i]} ({s2[i]/24*100:.0f}%)", ha="center", va="center", color="white", fontweight="bold", fontsize=9.5)
        ax1.text(x[i], 24.6, f"Mean: {means[i]:.2f} / 2.00", ha="center", va="bottom", fontweight="bold", fontsize=10, color="#0F172A")

    ax1.set_xticks(x)
    ax1.set_xticklabels(models, fontsize=10.5, fontweight="bold")
    ax1.set_ylim(0, 32.5)
    ax1.set_ylabel("Number of Audited Clips (Total = 24 / model)")
    ax1.set_title("Acoustic Evidence Quality Distribution (24-Clip Audit)", fontsize=11.5, fontweight="bold")
    ax1.legend(loc="upper center", fontsize=8.5, frameon=True, ncol=1)
    ax1.grid(axis="y", linestyle="--", alpha=0.3)

    # Mean evidence score by emotion across the 24 clips (4 clips per emotion)
    emo_x = np.arange(len(EMOTIONS))
    bw = 0.35
    palette = ["#2563EB", "#EA580C"]
    for idx, m in enumerate(models):
        mdf = audit_long_df[audit_long_df["model"] == m]
        e_means = [float(mdf[mdf["true_emotion"] == e]["evidence_score"].mean()) for e in EMOTIONS]
        offset = (idx - 0.5) * bw
        bars = ax2.bar(emo_x + offset, e_means, bw * 0.92, label=m, color=palette[idx], alpha=0.9)
        for b, v in zip(bars, e_means):
            ax2.text(b.get_x() + b.get_width() / 2, v + 0.04, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5)
    ax2.set_xticks(emo_x)
    ax2.set_xticklabels(EMOTIONS, fontsize=10)
    ax2.set_ylim(0, 2.25)
    ax2.axhline(1.0, color="#64748B", linestyle=":", linewidth=1.0, label="Score 1.0 (Generic Threshold)")
    ax2.set_ylabel("Mean Evidence Score (0 to 2)")
    ax2.set_title("Mean Acoustic Evidence Score by True Emotion (n=4/class)", fontsize=11.5, fontweight="bold")
    ax2.legend(fontsize=8.5, frameon=True)
    ax2.grid(axis="y", linestyle="--", alpha=0.3)

    fig.tight_layout()
    fig.savefig(figures_dir / "evidence_quality_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # Plot 2: Predicted Emotion Distribution Bias & Self-Confidence Calibration (120 clips)
    q_df = pd.read_csv(pred_dir / "qwen2.5_omni_7b.csv")
    m_df = pd.read_csv(pred_dir / "minicpm_o_2.6.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 4.9), dpi=200, gridspec_kw={"width_ratios": [1.45, 1.05]})
    cats = EMOTIONS + ["INVALID\n('angry')"]
    cat_keys = EMOTIONS + ["INVALID"]
    xc = np.arange(len(cats))
    q_cnts = [int((q_df["pred_emotion"] == k).sum()) for k in cat_keys]
    m_cnts = [int((m_df["pred_emotion"] == k).sum()) for k in cat_keys]

    b1 = ax1.bar(xc - bw / 2, q_cnts, bw * 0.92, label="Qwen2.5-Omni-7B", color="#2563EB", alpha=0.9)
    b2 = ax1.bar(xc + bw / 2, m_cnts, bw * 0.92, label="MiniCPM-o 2.6", color="#EA580C", alpha=0.9)
    ax1.axhline(20, color="#10B981", linestyle="--", linewidth=1.4, label="Ground-Truth Balanced Count (20/class)")
    for b, v in zip(b1, q_cnts):
        ax1.text(b.get_x() + b.get_width() / 2, v + 1.5, str(v), ha="center", va="bottom", fontsize=8.5, color="#1E3A8A", fontweight="bold")
    for b, v in zip(b2, m_cnts):
        ax1.text(b.get_x() + b.get_width() / 2, v + 1.5, str(v), ha="center", va="bottom", fontsize=8.5, color="#9A3412", fontweight="bold")
    ax1.set_xticks(xc)
    ax1.set_xticklabels(cats, fontsize=9.5)
    ax1.set_ylim(0, 120)
    ax1.set_ylabel("Predicted Clip Count (Total = 120)")
    ax1.set_title("Severe 'Neutral' Prediction Collapse on Semantically Neutral Text", fontsize=11.5, fontweight="bold")
    ax1.legend(fontsize=8.5, frameon=True)
    ax1.grid(axis="y", linestyle="--", alpha=0.3)

    # Confidence vs Accuracy calibration & template repetition rate
    diag_labels = ["Mean Conf\n(Correct)", "Mean Conf\n(Wrong)", "Unique Evidence\nRatio (Unique/120)"]
    xd = np.arange(len(diag_labels))
    q_vals = [
        float(q_df[q_df["pred_emotion"] == q_df["true_emotion"]]["confidence"].mean()) * 100,
        float(q_df[q_df["pred_emotion"] != q_df["true_emotion"]]["confidence"].mean()) * 100,
        q_df["evidence"].nunique() / 120.0 * 100,
    ]
    m_vals = [
        float(m_df[m_df["pred_emotion"] == m_df["true_emotion"]]["confidence"].mean()) * 100,
        float(m_df[m_df["pred_emotion"] != m_df["true_emotion"]]["confidence"].mean()) * 100,
        m_df["evidence"].nunique() / 120.0 * 100,
    ]
    b3 = ax2.bar(xd - bw / 2, q_vals, bw * 0.92, label="Qwen2.5-Omni-7B", color="#2563EB", alpha=0.9)
    b4 = ax2.bar(xd + bw / 2, m_vals, bw * 0.92, label="MiniCPM-o 2.6", color="#EA580C", alpha=0.9)
    for b, v in zip(b3, q_vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    for b, v in zip(b4, m_vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.set_xticks(xd)
    ax2.set_xticklabels(diag_labels, fontsize=9.5)
    ax2.set_ylim(0, 105)
    ax2.set_ylabel("Percentage (%)")
    ax2.set_title("Overconfidence & Evidence Template Repetition", fontsize=11.5, fontweight="bold")
    ax2.legend(fontsize=8.5, frameon=True)
    ax2.grid(axis="y", linestyle="--", alpha=0.3)

    fig.tight_layout()
    fig.savefig(figures_dir / "prediction_and_confidence_distribution.png", bbox_inches="tight")
    plt.close(fig)
    print("Generated evidence_quality_comparison.png and prediction_and_confidence_distribution.png")


if __name__ == "__main__":
    main()
