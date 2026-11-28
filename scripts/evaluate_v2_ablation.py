"""Evaluate v2 (Anti-Neutral Prompt) and run controlled ablation against v1 (Baseline Prompt).

Directly tests the hypothesis in 开源模型设计.md:
1. Quantifies how much the 'default neutral rate' is prompt-steerable (v1 -> v2).
2. Compares Accuracy, Macro-F1, and per-emotion F1/Recall (whether Macro-F1 rises or stays flat/drops
   when models are discouraged from falling back to neutral).
3. Tracks clip-level transitions (where do former v1 'neutral' predictions move in v2, and how often
   do those flips hit the ground-truth emotion vs wrong emotions?).
4. Evaluates whether models obey 'reflect that weakness in confidence' across intensities & correctness.
5. Generates full standalone v2 tables/figures AND v1-vs-v2 ablation comparison figures.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from evaluate_and_analyze import (
    EMOTIONS,
    INTENSITIES,
    compute_metrics,
    export_combined_and_cases,
    load_predictions,
    plot_figures,
    setup_matplotlib_fonts,
)


def plot_ablation_figures(
    v1_models: dict[str, pd.DataFrame],
    v2_models: dict[str, pd.DataFrame],
    v1_overall: pd.DataFrame,
    v2_overall: pd.DataFrame,
    v1_per_emo: pd.DataFrame,
    v2_per_emo: pd.DataFrame,
    ablation_df: pd.DataFrame,
    trans_summary_df: pd.DataFrame,
    figures_dir: Path,
):
    figures_dir.mkdir(parents=True, exist_ok=True)
    model_names = [m for m in v1_models if m in v2_models]

    # Figure A: Neutral Prediction Rate Drop vs Accuracy & Macro-F1 Shift (Core Hypothesis Test)
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.3), dpi=200)
    colors_v1 = ["#93C5FD", "#FDBA74"]
    colors_v2 = ["#1D4ED8", "#C2410C"]

    for idx, mname in enumerate(model_names):
        ax = axes[idx]
        r1 = ablation_df[(ablation_df["model"] == mname) & (ablation_df["variant"] == "v1_baseline")].iloc[0]
        r2 = ablation_df[(ablation_df["model"] == mname) & (ablation_df["variant"] == "v2_anti_neutral")].iloc[0]

        keys = ["neutral_pred_rate", "accuracy", "macro_f1", "valid_json_rate"]
        labels = ["Predicted\n'neutral' Rate", "Overall\nAccuracy", "Macro-F1\n(Main Metric)", "Closed-List\nValid Rate"]
        x = np.arange(len(keys))
        w = 0.35

        vals1 = [float(r1[k]) * 100 for k in keys]
        vals2 = [float(r2[k]) * 100 for k in keys]

        b1 = ax.bar(x - w / 2, vals1, w * 0.94, label="v1 Baseline Prompt", color=colors_v1[idx], edgecolor="#475569", linewidth=0.6)
        b2 = ax.bar(x + w / 2, vals2, w * 0.94, label="v2 Anti-Neutral Prompt", color=colors_v2[idx], edgecolor="#0F172A", linewidth=0.6)

        for b, v in zip(b1, vals1):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, color="#334155")
        for b, v1_val, v2_val in zip(b2, vals1, vals2):
            delta = v2_val - v1_val
            sign = "+" if delta >= 0 else ""
            ax.text(
                b.get_x() + b.get_width() / 2,
                v2_val + 1.2,
                f"{v2_val:.1f}%\n({sign}{delta:.1f})",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
                color="#0F172A",
            )

        ax.axhline(16.67, color="#10B981", linestyle=":", linewidth=1.2, label="True Neutral Prior (16.7%)")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9.5)
        ax.set_ylim(0, 128)
        ax.set_ylabel("Percentage (%)")
        ax.set_title(f"{mname}: v1 Baseline vs v2 Anti-Neutral Intervention", fontsize=11.5, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(loc="upper center", fontsize=8.5, frameon=True)

    fig.suptitle(
        "Prompt Intervention Ablation: Does Suppressing Default 'Neutral' Improve Acoustic Emotion F1?",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(figures_dir / "v1_vs_v2_core_ablation.png", bbox_inches="tight")
    plt.close(fig)

    # Figure B: 2x2 Confusion Matrices (Rows = Models, Cols = v1 Baseline vs v2 Anti-Neutral)
    fig, axes = plt.subplots(len(model_names), 2, figsize=(13.6, 5.9 * len(model_names)), dpi=200)
    if len(model_names) == 1:
        axes = np.array([axes])

    cols = EMOTIONS + ["INVALID"]
    for r_idx, mname in enumerate(model_names):
        for c_idx, (v_label, m_dict, ov_df) in enumerate(
            [("v1 Baseline", v1_models, v1_overall), ("v2 Anti-Neutral", v2_models, v2_overall)]
        ):
            ax = axes[r_idx, c_idx]
            df = m_dict[mname]
            cm = np.zeros((len(EMOTIONS), len(cols)), dtype=int)
            for t, p in zip(df["emotion"], df["pred_emotion"]):
                ti = EMOTIONS.index(t)
                pi = cols.index(p) if p in cols else len(EMOTIONS)
                cm[ti, pi] += 1

            im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=20)
            ax.set_xticks(range(len(cols)))
            ax.set_xticklabels(cols, rotation=30, ha="right", fontsize=9.5)
            ax.set_yticks(range(len(EMOTIONS)))
            ax.set_yticklabels(EMOTIONS, fontsize=9.5)
            acc = float(ov_df.loc[ov_df["model"] == mname, "accuracy"].iloc[0]) * 100
            mf1 = float(ov_df.loc[ov_df["model"] == mname, "macro_f1"].iloc[0]) * 100
            neu_cnt = int((df["pred_emotion"] == "neutral").sum())
            ax.set_title(
                f"{mname} [{v_label}]\nAcc: {acc:.1f}% | Macro-F1: {mf1:.1f}% | Pred Neutral: {neu_cnt}/120",
                fontsize=10.8,
                fontweight="bold",
                pad=8,
            )
            if c_idx == 0:
                ax.set_ylabel("True Emotion", fontsize=9.5)
            if r_idx == len(model_names) - 1:
                ax.set_xlabel("Predicted Emotion", fontsize=9.5)

            for i in range(cm.shape[0]):
                for j in range(cm.shape[1]):
                    val = cm[i, j]
                    color = "white" if val >= 11 else ("#0F172A" if val > 0 else "#94A3B8")
                    weight = "bold" if (i == j and val > 0) or val >= 5 else "normal"
                    ax.text(j, i, str(val), ha="center", va="center", color=color, fontsize=9.5, fontweight=weight)

    fig.subplots_adjust(hspace=0.36, wspace=0.18)
    fig.colorbar(im, ax=axes, fraction=0.02, pad=0.025, label="Clip Count (n=20 per row)")
    fig.suptitle("Confusion Matrix Shift: v1 Baseline vs v2 Anti-Neutral Prompt", fontsize=13.5, fontweight="bold", y=0.98)
    fig.savefig(figures_dir / "v1_vs_v2_confusion_matrices.png", bbox_inches="tight")
    plt.close(fig)

    # Figure C: Per-Emotion F1 Shift (v1 vs v2) for Both Models
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.9), dpi=200)
    x = np.arange(len(EMOTIONS))
    w = 0.36
    for idx, mname in enumerate(model_names):
        ax = axes[idx]
        s1 = v1_per_emo[v1_per_emo["model"] == mname].set_index("emotion").loc[EMOTIONS]["f1"] * 100
        s2 = v2_per_emo[v2_per_emo["model"] == mname].set_index("emotion").loc[EMOTIONS]["f1"] * 100
        b1 = ax.bar(x - w / 2, s1.values, w * 0.94, label="v1 Baseline", color=colors_v1[idx], edgecolor="#475569", linewidth=0.6)
        b2 = ax.bar(x + w / 2, s2.values, w * 0.94, label="v2 Anti-Neutral", color=colors_v2[idx], edgecolor="#0F172A", linewidth=0.6)
        for b, v in zip(b1, s1.values):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
        for b, v in zip(b2, s2.values):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(EMOTIONS, fontsize=10)
        ax.set_ylim(0, 105)
        ax.set_ylabel("F1 Score (%)")
        ax.set_title(f"{mname}: Per-Emotion F1 (v1 vs v2)", fontsize=11.5, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(fontsize=8.5, frameon=True)

    fig.tight_layout()
    fig.savefig(figures_dir / "v1_vs_v2_per_emotion_f1.png", bbox_inches="tight")
    plt.close(fig)

    # Figure D: Destiny of Former v1 'Neutral' Predictions & Confidence Calibration Shift
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.0), dpi=200, gridspec_kw={"width_ratios": [1.3, 1.15]})

    # Left: Stacked breakdown of clips that were predicted 'neutral' in v1 on NON-NEUTRAL ground-truth clips
    mx = np.arange(len(model_names))
    stayed_neu = [int(trans_summary_df.loc[trans_summary_df["model"] == m, "non_neu_v1_neu_stayed_neutral"].iloc[0]) for m in model_names]
    flipped_right = [int(trans_summary_df.loc[trans_summary_df["model"] == m, "non_neu_v1_neu_flipped_to_true"].iloc[0]) for m in model_names]
    flipped_wrong = [int(trans_summary_df.loc[trans_summary_df["model"] == m, "non_neu_v1_neu_flipped_to_wrong_valid"].iloc[0]) for m in model_names]
    flipped_inv = [int(trans_summary_df.loc[trans_summary_df["model"] == m, "non_neu_v1_neu_flipped_to_invalid"].iloc[0]) for m in model_names]

    bw = 0.46
    ax1.bar(mx, stayed_neu, bw, label="Stayed 'neutral' (Unmoved)", color="#94A3B8")
    ax1.bar(mx, flipped_right, bw, bottom=stayed_neu, label="Flipped -> TRUE Emotion (Genuine Gain)", color="#10B981")
    b_w_bot = np.array(stayed_neu) + np.array(flipped_right)
    ax1.bar(mx, flipped_wrong, bw, bottom=b_w_bot, label="Flipped -> WRONG Emotion (Misdirected Guess)", color="#F59E0B")
    b_i_bot = b_w_bot + np.array(flipped_wrong)
    ax1.bar(mx, flipped_inv, bw, bottom=b_i_bot, label="Flipped -> INVALID (e.g. 'angry')", color="#EF4444")

    totals = b_i_bot + np.array(flipped_inv)
    for i in range(len(model_names)):
        y_cursor = 0
        for seg, txt_col in [(stayed_neu[i], "#0F172A"), (flipped_right[i], "white"), (flipped_wrong[i], "#0F172A"), (flipped_inv[i], "white")]:
            if seg >= 4:
                ax1.text(mx[i], y_cursor + seg / 2, f"{seg}", ha="center", va="center", fontsize=9.5, fontweight="bold", color=txt_col)
            y_cursor += seg
        ax1.text(mx[i], totals[i] + 1.8, f"Total v1 False-Neutral = {totals[i]}", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    ax1.set_xticks(mx)
    ax1.set_xticklabels(model_names, fontsize=10.5, fontweight="bold")
    ax1.set_ylim(0, max(totals) + 22)
    ax1.set_ylabel("Number of Non-Neutral Clips")
    ax1.set_title("Where Did v1 False-'Neutral' Clips Go Under v2 Prompt?", fontsize=11.5, fontweight="bold")
    ax1.legend(loc="upper left", fontsize=8.2, frameon=True)
    ax1.grid(axis="y", linestyle="--", alpha=0.3)

    # Right: Confidence Calibration across Intensities in v2 (Did models reflect weak evidence in confidence?)
    int_order = ["Low", "Medium", "High", "Unspecified"]
    xi = np.arange(len(int_order))
    iw = 0.2
    for idx, mname in enumerate(model_names):
        df1 = v1_models[mname]
        df2 = v2_models[mname]
        c1 = [float(pd.to_numeric(df1[df1["intensity"] == lv]["confidence"], errors="coerce").mean()) for lv in int_order]
        c2 = [float(pd.to_numeric(df2[df2["intensity"] == lv]["confidence"], errors="coerce").mean()) for lv in int_order]
        ax2.plot(xi, c1, linestyle="--", marker="o", color=colors_v1[idx], linewidth=1.8, label=f"{mname} (v1)")
        ax2.plot(xi, c2, linestyle="-", marker="s", color=colors_v2[idx], linewidth=2.2, label=f"{mname} (v2)")
        for x_pt, y_pt in zip(xi, c2):
            ax2.text(x_pt, y_pt + (0.025 if idx == 1 else -0.045), f"{y_pt:.2f}", ha="center", fontsize=8.5, fontweight="bold", color=colors_v2[idx])

    ax2.set_xticks(xi)
    ax2.set_xticklabels(int_order, fontsize=10)
    ax2.set_ylim(0.3, 1.05)
    ax2.set_ylabel("Mean Self-Reported Confidence (0~1)")
    ax2.set_title("Confidence Sensitivity by Intensity (v1 vs v2)", fontsize=11.5, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(fontsize=8.5, frameon=True, loc="lower right")

    fig.tight_layout()
    fig.savefig(figures_dir / "v1_vs_v2_transitions_and_confidence.png", bbox_inches="tight")
    plt.close(fig)


def main():
    root = Path(__file__).resolve().parents[1]
    data_dir = root / "data" / "cremad_eval_120_balanced"
    v1_pred_dir = root / "results" / "predictions"
    v2_root = root / "results_v2"
    v2_pred_dir = v2_root / "predictions"
    v2_tables_dir = v2_root / "tables"
    v2_figures_dir = v2_root / "figures"
    v2_tables_dir.mkdir(parents=True, exist_ok=True)
    v2_figures_dir.mkdir(parents=True, exist_ok=True)

    setup_matplotlib_fonts()
    ref_df = pd.read_csv(data_dir / "reference.csv")
    ac_df = pd.read_csv(root / "results" / "tables" / "acoustic_features_120.csv")

    v1_models = load_predictions(v1_pred_dir, ref_df, ac_df)
    v2_models = load_predictions(v2_pred_dir, ref_df, ac_df)

    # 1. Compute standalone v2 metrics & plots
    v2_overall, v2_per_emo, v2_intensity, v2_conf_pairs, v2_sex = compute_metrics(v2_models, v2_tables_dir)
    export_combined_and_cases(v2_models, data_dir, v2_tables_dir)
    plot_figures(v2_models, v2_overall, v2_per_emo, v2_intensity, v2_figures_dir)

    v1_overall = pd.read_csv(root / "results" / "tables" / "overall_metrics.csv")
    v1_per_emo = pd.read_csv(root / "results" / "tables" / "per_emotion_metrics.csv")

    # 2. Build direct v1 vs v2 ablation table & transition analysis
    ablation_rows = []
    trans_rows = []
    for mname in v2_models:
        for v_tag, m_dict, ov_df in [("v1_baseline", v1_models, v1_overall), ("v2_anti_neutral", v2_models, v2_overall)]:
            df = m_dict[mname]
            ov = ov_df[ov_df["model"] == mname].iloc[0]
            neu_cnt = int((df["pred_emotion"] == "neutral").sum())
            uniq_ev = int(df["evidence"].nunique())
            conf_std = float(pd.to_numeric(df["confidence"], errors="coerce").std())
            ablation_rows.append(
                {
                    "model": mname,
                    "variant": v_tag,
                    "neutral_pred_count": neu_cnt,
                    "neutral_pred_rate": round(neu_cnt / len(df), 4),
                    "accuracy": float(ov["accuracy"]),
                    "macro_f1": float(ov["macro_f1"]),
                    "macro_precision": float(ov["macro_precision"]),
                    "macro_recall": float(ov["macro_recall"]),
                    "valid_json_count": int(ov["valid_json_count"]),
                    "valid_json_rate": float(ov["valid_json_rate"]),
                    "latency_mean_ms": float(ov["latency_mean_ms"]),
                    "latency_p95_ms": float(ov["latency_p95_ms"]),
                    "mean_confidence": ov["mean_confidence"],
                    "std_confidence": round(conf_std, 4),
                    "mean_confidence_correct": ov["mean_confidence_correct"],
                    "mean_confidence_wrong": ov["mean_confidence_wrong"],
                    "unique_evidence_count": uniq_ev,
                }
            )

        # Clip-level transition from v1 -> v2
        df1 = v1_models[mname].set_index("sample_id")
        df2 = v2_models[mname].set_index("sample_id")
        joined = pd.DataFrame(
            {
                "true_emotion": df1["emotion"],
                "intensity": df1["intensity"],
                "v1_pred": df1["pred_emotion"],
                "v2_pred": df2["pred_emotion"],
                "v1_conf": pd.to_numeric(df1["confidence"], errors="coerce"),
                "v2_conf": pd.to_numeric(df2["confidence"], errors="coerce"),
                "v1_evidence": df1["evidence"],
                "v2_evidence": df2["evidence"],
            }
        )
        slug = mname.lower().replace(" ", "_").replace("-", "_").replace(".", "_")
        joined.to_csv(v2_tables_dir / f"v1_to_v2_clip_transitions_{slug}.csv")

        # Analyze false-neutral clips in v1 (true_emotion != 'neutral' and v1_pred == 'neutral')
        fn_v1 = joined[(joined["true_emotion"] != "neutral") & (joined["v1_pred"] == "neutral")]
        tn_v1 = joined[(joined["true_emotion"] == "neutral") & (joined["v1_pred"] == "neutral")]
        flipped_fn = fn_v1[fn_v1["v2_pred"] != "neutral"]
        hit_true = int((flipped_fn["v2_pred"] == flipped_fn["true_emotion"]).sum())
        hit_inv = int((flipped_fn["v2_pred"] == "INVALID").sum())
        hit_wrong_valid = int(len(flipped_fn) - hit_true - hit_inv)

        trans_rows.append(
            {
                "model": mname,
                "total_changed_predictions": int((joined["v1_pred"] != joined["v2_pred"]).sum()),
                "v1_false_neutral_total": len(fn_v1),
                "non_neu_v1_neu_stayed_neutral": int((fn_v1["v2_pred"] == "neutral").sum()),
                "non_neu_v1_neu_flipped_total": len(flipped_fn),
                "non_neu_v1_neu_flipped_to_true": hit_true,
                "non_neu_v1_neu_flipped_to_wrong_valid": hit_wrong_valid,
                "non_neu_v1_neu_flipped_to_invalid": hit_inv,
                "flip_precision_among_moved_false_neutrals": round(hit_true / max(len(flipped_fn), 1), 4),
                "true_neutral_retained_in_v2": int((tn_v1["v2_pred"] == "neutral").sum()),
                "true_neutral_false_alarm_in_v2": int((tn_v1["v2_pred"] != "neutral").sum()),
            }
        )

    ablation_df = pd.DataFrame(ablation_rows)
    trans_summary_df = pd.DataFrame(trans_rows)
    ablation_df.to_csv(v2_tables_dir / "v1_vs_v2_ablation_summary.csv", index=False)
    trans_summary_df.to_csv(v2_tables_dir / "v1_vs_v2_transition_summary.csv", index=False)

    plot_ablation_figures(
        v1_models,
        v2_models,
        v1_overall,
        v2_overall,
        v1_per_emo,
        v2_per_emo,
        ablation_df,
        trans_summary_df,
        v2_figures_dir,
    )

    print("=== v1 vs v2 Ablation Summary ===")
    print(ablation_df.to_string(index=False))
    print("\n=== v1 -> v2 Transition Summary ===")
    print(trans_summary_df.to_string(index=False))
    print("\n=== v2 Per-Emotion Metrics ===")
    print(v2_per_emo.to_string(index=False))
    print("\n=== v2 Intensity Metrics ===")
    print(v2_intensity.to_string(index=False))


if __name__ == "__main__":
    main()
