"""Score 24-clip acoustic evidence audit for v2 (Anti-Neutral Prompt) and generate v2 charts."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

EMOTIONS = ["anger", "disgust", "fear", "happy", "neutral", "sad"]

AUDIT_SCORES_V2: dict[str, tuple[int, str, int, str]] = {
    # ANGER (4)
    "s035": (
        0,
        "v2 退回中性模板称音高平稳，与实测显著高基频 (377.1Hz, +1.52z) 及 22.2dB 动态范围矛盾",
        0,
        "声称音高音量无显著变化，与女性高基频 (+1.52z) 不符",
    ),
    "s063": (
        2,
        "v2 成功打破中性沉默：虽标签写 'angry' 触发闭集词性违规，但准确指出高音高 (347.4Hz, +1.21z) 与大音量 (-24.0dB, +1.27z)",
        0,
        "声称音高和响度平稳一致，与 +1.21z 高基频和 +1.27z 大音量不符",
    ),
    "s002": (
        2,
        "虽标签写 'angry' 触发闭集违规，但声学描述准确指出极高音高 (339.3Hz, +2.17z) 与强响度 (-12.8dB, +2.14z)",
        2,
        "虽标签写 'angry' 触发闭集违规，但准确描述出高响度强力发声 (-12.8dB, +2.14z) 与抬升音高 (339.3Hz, +2.17z)",
    ),
    "s049": (
        1,
        "捕捉到音高偏高上扬 (191.4Hz, 斜率+40.7Hz)，但描述为 'bright and lively' 偏正效价，忽略愤怒紧绷音质",
        0,
        "声称正常语速且无音高音量变化，忽略偏强响度 (-23.4dB, +0.88z) 与上扬基频",
    ),
    # DISGUST (4)
    "s013": (
        0,
        "套用平稳模板，漏检极低音量 (-37.5dB, -0.80z)、5处停顿 (1.17s) 与极慢语速 (0.90Hz, -1.87z)",
        0,
        "声称语调中性音高平稳，漏检极慢断续节奏与低沉气声",
    ),
    "s005": (
        0,
        "套用平稳模板，实际拉长且含6处停顿 (1.13s)、语速极慢 (-1.19z)、音高下倾 (-103.1Hz)",
        0,
        "声称无显著音高响度变化，与 8.54 半音跨度及 6 处停顿不符",
    ),
    "s041": (
        0,
        "套用平稳模板，忽略高强度厌恶 21.8dB 动态起伏与偏慢拖音节奏 (-0.68z)",
        0,
        "声称单调无音高响度变化，与 21.8dB 动态起伏不符",
    ),
    "s031": (
        1,
        "v2 脱离 neutral 改判 sad：准确捕捉到低基频 (98.4Hz) 与句内停顿拖沓感 (3处共0.85s)，但未识出厌恶音质且局部音节速率偏快",
        0,
        "声称中性平稳无变化，忽略低沉基频 (98.4Hz)、极弱音量 (-37.6dB) 与3处停顿",
    ),
    # FEAR (4)
    "s073": (
        0,
        "套用平稳模板，忽略低声迟疑 (-36.0dB)、2处停顿 (0.73s) 与慢语速 (-1.56z)",
        0,
        "声称无显著变化，忽略低声迟疑与慢速停顿 (-1.56z)",
    ),
    "s008": (
        0,
        "套用平稳模板，与男性高基频 (265.4Hz, +1.36z) 及高响度 (-19.8dB, +1.31z) 完全相反",
        2,
        "虽标签写 'angry' 违规，但声学描述准确捕捉上升基频 (+50.5Hz斜率, 265.4Hz) 与强力急促发声 (+1.31z)",
    ),
    "s017": (
        0,
        "v2 出现反向幻觉：从 v1 正确的恐惧高音抖动退化为声称 'low pitch and slow rhythm' (sad)，与 305.1Hz (+0.77z) 及偏快语速 (+0.59z) 矛盾",
        0,
        "声称中性音高与中等响度，漏检高强度恐惧高基频与 22.1dB 动态波动",
    ),
    "s106": (
        0,
        "套用平稳模板，忽略偏高基频 (302.3Hz, +0.74z)、强响度 (-24.0dB, +1.27z) 与 0.70s 停顿",
        0,
        "声称中性音高与平稳节奏，与 +1.27z 较强响度及 0.70s 停顿不符",
    ),
    # HAPPY (4)
    "s043": (
        1,
        "预测 happy 正确且命中高基频 (340.7Hz, +1.14z)，但后半句仍套用 'quick rhythm' 模板 (实测语速偏慢 -0.48z)",
        0,
        "声称无音高响度变化，忽略 +1.14z 高基频",
    ),
    "s010": (
        0,
        "套用无变化模板，与 18.6 半音宽音域及极快语速 (5.88Hz, +2.82z) 严重矛盾",
        0,
        "声称单调无变化，完全漏掉 18.6 半音起伏与极快语速 (+2.82z)",
    ),
    "s075": (
        0,
        "套用无变化模板，与 21.5 半音大幅上扬语调及高响度 (-18.3dB, +1.49z) 相反",
        0,
        "声称音高音量正常，忽略 +1.49z 高响度与 21.5 半音音域跨度",
    ),
    "s042": (
        1,
        "动态范围较小 (10.7dB) 部分沾边，但套用固定无起伏模板，忽略 8.25 半音起伏与轻快语速 (+0.43z)",
        1,
        "部分符合中等响度，但笼统套用无变化模板",
    ),
    # SAD (4)
    "s057": (
        0,
        "套用平稳模板，与极弱音量 (-41.1dB, -1.25z)、极慢语速 (-1.56z) 及 4 处停顿 (1.31s) 矛盾",
        0,
        "声称无显著变化，忽略极弱音量与长停顿",
    ),
    "s030": (
        0,
        "套用平稳无停顿模板，与 -39.6dB (-1.03z) 极弱音量及 9 处断续停顿 (1.59s) 矛盾",
        0,
        "声称平稳无变化，忽略弱音量与密集停顿",
    ),
    "s012": (
        2,
        "预测 sad 正确 (且置信度下调为 0.7)，准确指出低沉压抑音调与缓慢节奏 (语速 -0.80z, 音量 -41.1dB, 停顿1.0s)",
        0,
        "声称单调无变化，忽略极弱音量与慢速悲伤停顿",
    ),
    "s026": (
        0,
        "延续声学幻觉：声称高音高且颤抖 (fear)，与实测极低弱男声悲伤语调 (-40.1dB) 相反",
        0,
        "v2 从 v1 正确的 sad 退化回 neutral 平静模板，丢失了对低沉缓慢语调的描述",
    ),
    # NEUTRAL (4)
    "s039": (
        1,
        "预测正确，但系高频模板套话，忽略句末 11.9 半音自然降调",
        1,
        "预测正确，但采用通用 'Monotone speech' 套话，属笼统描述",
    ),
    "s059": (
        1,
        "预测正确且窄音域 (2.98半音) 相符，但属通用套话且漏掉 0.72s 停顿与慢语速 (-1.37z)",
        1,
        "预测正确，但属通用 'Monotone speech' 模板，未提及句中停顿",
    ),
    "s004": (
        1,
        "预测正确，但对 4.77s 含 5 处停顿 (1.40s) 的样本仍套用无变化模板，属笼统解释",
        1,
        "预测正确，但同样复用 'Monotone speech' 套话，忽略 5 处停顿",
    ),
    "s062": (
        1,
        "预测正确，但复用通用平稳模板且忽略 0.61s 停顿，定为 1 分笼统",
        1,
        "预测正确，复用通用 'Monotone speech' 模板，定为 1 分笼统",
    ),
}


def main():
    root = Path(__file__).resolve().parents[1]
    v2_root = root / "results_v2"
    tables_dir = v2_root / "tables"
    figures_dir = v2_root / "figures"
    pred_dir = v2_root / "predictions"
    figures_dir.mkdir(parents=True, exist_ok=True)

    merged = pd.read_csv(tables_dir / "evidence_audit_24_merged.csv")
    long_rows = []
    for _, row in merged.iterrows():
        sid = row["sample_id"]
        q_score, q_note, m_score, m_note = AUDIT_SCORES_V2[sid]
        ac_summary = (
            f"F0={row['f0_mean_hz']:.1f}Hz (z={row['f0_mean_hz_sex_z']:+.2f}, range={row['f0_range_semitones']:.1f}st), "
            f"RMS={row['rms_mean_db']:.1f}dB (z={row['rms_mean_db_sex_z']:+.2f}), "
            f"Rate={row['syllable_rate_hz']:.2f}Hz (z={row['syllable_rate_hz_sex_z']:+.2f}), "
            f"Pauses={int(row['pause_count'])} ({row['pause_total_s']:.2f}s)"
        )
        for mname, prefix, sc, nt in [
            ("Qwen2.5-Omni-7B", "qwen2.5_omni_7b", q_score, q_note),
            ("MiniCPM-o 2.6", "minicpm_o_2.6", m_score, m_note),
        ]:
            long_rows.append(
                {
                    "sample_id": sid,
                    "true_emotion": row["emotion"],
                    "intensity": row["intensity"],
                    "sex": row["sex"],
                    "sentence_id": row["sentence_id"],
                    "acoustic_measurements": ac_summary,
                    "model": mname,
                    "pred_emotion": row[f"{prefix}_pred"],
                    "pred_correct": bool(row[f"{prefix}_correct"]),
                    "valid_json": bool(row[f"{prefix}_valid"]),
                    "evidence": row[f"{prefix}_evidence"],
                    "evidence_score": sc,
                    "audit_rationale": nt,
                }
            )

    audit_long_df = pd.DataFrame(long_rows)
    audit_long_df.to_csv(tables_dir / "evidence_audit_24_scored.csv", index=False)

    summary_rows = []
    for mname, mdf in audit_long_df.groupby("model", sort=False):
        c0 = int((mdf["evidence_score"] == 0).sum())
        c1 = int((mdf["evidence_score"] == 1).sum())
        c2 = int((mdf["evidence_score"] == 2).sum())
        corr_df = mdf[mdf["pred_correct"]]
        wrong_df = mdf[~mdf["pred_correct"]]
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
                "correct_pred_but_vague_or_wrong_evidence": int((corr_df["evidence_score"] <= 1).sum()),
                "wrong_or_invalid_pred_but_score2_evidence": int((wrong_df["evidence_score"] == 2).sum()),
            }
        )
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(tables_dir / "evidence_audit_summary.csv", index=False)
    print(summary_df.to_string(index=False))

    # Plot v2 Evidence Quality Comparison
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.1), dpi=200, gridspec_kw={"width_ratios": [1.15, 1.45]})
    models = ["Qwen2.5-Omni-7B", "MiniCPM-o 2.6"]
    s0 = [int(summary_df.loc[summary_df["model"] == m, "score_0_contradicts"].iloc[0]) for m in models]
    s1 = [int(summary_df.loc[summary_df["model"] == m, "score_1_vague"].iloc[0]) for m in models]
    s2 = [int(summary_df.loc[summary_df["model"] == m, "score_2_specific_match"].iloc[0]) for m in models]
    means = [float(summary_df.loc[summary_df["model"] == m, "mean_score_out_of_2"].iloc[0]) for m in models]

    x = np.arange(len(models))
    w = 0.48
    ax1.bar(x, s0, w, label="0 = Contradicts / Missed Salient Cues", color="#EF4444", alpha=0.9)
    ax1.bar(x, s1, w, bottom=s0, label="1 = Vague / Generic Template", color="#F59E0B", alpha=0.9)
    ax1.bar(x, s2, w, bottom=np.array(s0) + np.array(s1), label="2 = Specific & Audibly Grounded", color="#10B981", alpha=0.9)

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
    ax1.set_title("v2 Anti-Neutral: Acoustic Evidence Quality (24 Clips)", fontsize=11.5, fontweight="bold")
    ax1.legend(loc="upper center", fontsize=8.5, frameon=True)
    ax1.grid(axis="y", linestyle="--", alpha=0.3)

    emo_x = np.arange(len(EMOTIONS))
    bw = 0.35
    palette = ["#1D4ED8", "#C2410C"]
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
    ax2.set_title("v2 Mean Evidence Score by True Emotion (n=4/class)", fontsize=11.5, fontweight="bold")
    ax2.legend(fontsize=8.5, frameon=True)
    ax2.grid(axis="y", linestyle="--", alpha=0.3)

    fig.tight_layout()
    fig.savefig(figures_dir / "evidence_quality_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # Plot v2 Prediction & Confidence Distribution
    q_df = pd.read_csv(pred_dir / "qwen2.5_omni_7b.csv")
    m_df = pd.read_csv(pred_dir / "minicpm_o_2.6.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 4.9), dpi=200, gridspec_kw={"width_ratios": [1.45, 1.05]})
    cats = EMOTIONS + ["INVALID\n('angry')"]
    cat_keys = EMOTIONS + ["INVALID"]
    xc = np.arange(len(cats))
    q_cnts = [int((q_df["pred_emotion"] == k).sum()) for k in cat_keys]
    m_cnts = [int((m_df["pred_emotion"] == k).sum()) for k in cat_keys]

    b1 = ax1.bar(xc - bw / 2, q_cnts, bw * 0.92, label="Qwen2.5-Omni-7B (v2)", color="#1D4ED8", alpha=0.9)
    b2 = ax1.bar(xc + bw / 2, m_cnts, bw * 0.92, label="MiniCPM-o 2.6 (v2)", color="#C2410C", alpha=0.9)
    ax1.axhline(20, color="#10B981", linestyle="--", linewidth=1.4, label="Ground-Truth Balanced Count (20/class)")
    for b, v in zip(b1, q_cnts):
        ax1.text(b.get_x() + b.get_width() / 2, v + 1.5, str(v), ha="center", va="bottom", fontsize=8.5, color="#1E3A8A", fontweight="bold")
    for b, v in zip(b2, m_cnts):
        ax1.text(b.get_x() + b.get_width() / 2, v + 1.5, str(v), ha="center", va="bottom", fontsize=8.5, color="#9A3412", fontweight="bold")
    ax1.set_xticks(xc)
    ax1.set_xticklabels(cats, fontsize=9.5)
    ax1.set_ylim(0, 120)
    ax1.set_ylabel("Predicted Clip Count (Total = 120)")
    ax1.set_title("v2 Anti-Neutral Prompt: Persistent 'Neutral' Collapse (86 & 106)", fontsize=11.5, fontweight="bold")
    ax1.legend(fontsize=8.5, frameon=True)
    ax1.grid(axis="y", linestyle="--", alpha=0.3)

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
    b3 = ax2.bar(xd - bw / 2, q_vals, bw * 0.92, label="Qwen2.5-Omni-7B (v2)", color="#1D4ED8", alpha=0.9)
    b4 = ax2.bar(xd + bw / 2, m_vals, bw * 0.92, label="MiniCPM-o 2.6 (v2)", color="#C2410C", alpha=0.9)
    for b, v in zip(b3, q_vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    for b, v in zip(b4, m_vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.set_xticks(xd)
    ax2.set_xticklabels(diag_labels, fontsize=9.5)
    ax2.set_ylim(0, 105)
    ax2.set_ylabel("Percentage (%)")
    ax2.set_title("v2 Confidence Calibration & Evidence Diversity", fontsize=11.5, fontweight="bold")
    ax2.legend(fontsize=8.5, frameon=True)
    ax2.grid(axis="y", linestyle="--", alpha=0.3)

    fig.tight_layout()
    fig.savefig(figures_dir / "prediction_and_confidence_distribution.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
