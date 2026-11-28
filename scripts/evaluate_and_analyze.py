"""Comprehensive evaluation, error analysis, and visualization for CREMA-D 120 benchmark.

Aligned with all requirements in 任务书.md (including ## 统一prompt & ## 输出要求):
1. Overall Accuracy, Macro-F1 (mean F1 across 6 classes), per-emotion Precision / Recall / F1
   (invalid predictions counted as errors, never dropped)
2. Individual 6x6 confusion matrix plots per model + side-by-side comparison plot
3. JSON validity rate (valid / 120), mean / P50 / P95 inference latency, confidence calibration
4. Emotion intensity breakdown (Low / Medium / High, with Unspecified listed separately)
5. Top confusion pairs per model, gender breakdown, 3 same-sentence multi-emotion groups, and disagreement/error cases
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

EMOTIONS = ["anger", "disgust", "fear", "happy", "neutral", "sad"]
INTENSITIES = ["Low", "Medium", "High", "Unspecified"]


def setup_matplotlib_fonts() -> bool:
    candidates = [
        "Noto Sans CJK SC",
        "SimHei",
        "WenQuanYi Micro Hei",
        "WenQuanYi Zen Hei",
        "Source Han Sans SC",
        "Droid Sans Fallback",
    ]
    available = {f.name for f in fm.fontManager.ttflist}
    for name in candidates:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            plt.rcParams["axes.unicode_minus"] = False
            return True
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    return False


def load_predictions(pred_dir: Path, ref_df: pd.DataFrame, ac_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    model_files = [
        ("Qwen2.5-Omni-7B", pred_dir / "qwen2.5_omni_7b.jsonl"),
        ("MiniCPM-o 2.6", pred_dir / "minicpm_o_2.6.jsonl"),
        ("GPT-Audio-1.5", pred_dir / "gpt_audio_1.5.jsonl"),
        ("Gemini 3.8 Flash", pred_dir / "gemini_3.8_flash.jsonl"),
    ]
    loaded = {}
    base = ref_df.merge(
        ac_df[
            [
                "sample_id",
                "sentence_text",
                "speech_span_s",
                "rms_mean_db",
                "rms_mean_db_sex_z",
                "dyn_range_db",
                "f0_mean_hz",
                "f0_mean_hz_sex_z",
                "f0_range_semitones",
                "f0_slope_hz",
                "f0_jitter_pct",
                "syllable_rate_hz",
                "syllable_rate_hz_sex_z",
                "pause_count",
                "pause_total_s",
                "spec_centroid_hz",
            ]
        ],
        on="sample_id",
        how="left",
    )
    for model_name, path in model_files:
        if not path.exists():
            continue
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        pdf = pd.DataFrame(rows)
        # Support both `valid`/`latency` (official schema) and legacy names
        if "valid" not in pdf.columns and "is_valid_json" in pdf.columns:
            pdf["valid"] = pdf["is_valid_json"]
        if "latency" not in pdf.columns and "latency_ms" in pdf.columns:
            pdf["latency"] = pdf["latency_ms"]
        drop_cols = [c for c in ["true_emotion", "audio_path"] if c in pdf.columns]
        merged = base.merge(pdf.drop(columns=drop_cols), on="sample_id", how="left")
        merged["pred_emotion"] = merged["pred_emotion"].fillna("INVALID")
        merged["valid"] = merged["valid"].fillna(False).astype(bool)
        # Ensure any invalid output is treated as wrong prediction
        merged.loc[~merged["valid"], "pred_emotion"] = "INVALID"
        merged["is_correct"] = merged["pred_emotion"] == merged["emotion"]
        loaded[model_name] = merged
    return loaded


def compute_metrics(models: dict[str, pd.DataFrame], tables_dir: Path):
    overall_rows = []
    per_class_rows = []
    intensity_rows = []
    confusion_pairs_rows = []
    sex_rows = []

    for model_name, df in models.items():
        y_true = df["emotion"].tolist()
        y_pred = df["pred_emotion"].tolist()
        acc = accuracy_score(y_true, y_pred)
        prec, rec, f1, sup = precision_recall_fscore_support(
            y_true, y_pred, labels=EMOTIONS, zero_division=0
        )
        macro_p = float(np.mean(prec))
        macro_r = float(np.mean(rec))
        macro_f1 = float(np.mean(f1))

        valid_rate = float(df["valid"].mean())
        strict_rate = float(df["strict_no_fence_json"].mean()) if "strict_no_fence_json" in df else valid_rate
        invalid_cnt = int((~df["valid"]).sum())
        lat_mean = float(df["latency"].mean())
        lat_p50 = float(np.percentile(df["latency"], 50))
        lat_p95 = float(np.percentile(df["latency"], 95))

        conf_valid = pd.to_numeric(df["confidence"], errors="coerce")
        conf_mean = float(conf_valid.mean()) if conf_valid.notna().any() else np.nan
        conf_corr = float(conf_valid[df["is_correct"]].mean()) if conf_valid[df["is_correct"]].notna().any() else np.nan
        conf_err = float(conf_valid[~df["is_correct"]].mean()) if conf_valid[~df["is_correct"]].notna().any() else np.nan

        overall_rows.append(
            {
                "model": model_name,
                "num_samples": len(df),
                "accuracy": round(acc, 4),
                "macro_precision": round(macro_p, 4),
                "macro_recall": round(macro_r, 4),
                "macro_f1": round(macro_f1, 4),
                "valid_json_count": len(df) - invalid_cnt,
                "invalid_json_count": invalid_cnt,
                "valid_json_rate": round(valid_rate, 4),
                "strict_no_fence_json_rate": round(strict_rate, 4),
                "latency_mean_ms": round(lat_mean, 2),
                "latency_p50_ms": round(lat_p50, 2),
                "latency_p95_ms": round(lat_p95, 2),
                "mean_confidence": round(conf_mean, 4) if not np.isnan(conf_mean) else None,
                "mean_confidence_correct": round(conf_corr, 4) if not np.isnan(conf_corr) else None,
                "mean_confidence_wrong": round(conf_err, 4) if not np.isnan(conf_err) else None,
            }
        )

        for emo, p, r, f, s in zip(EMOTIONS, prec, rec, f1, sup):
            per_class_rows.append(
                {
                    "model": model_name,
                    "emotion": emo,
                    "support": int(s),
                    "precision": round(float(p), 4),
                    "recall": round(float(r), 4),
                    "f1": round(float(f), 4),
                }
            )

        # Save both strict 6x6 confusion matrix CSV and full (6x7 with INVALID) CSV
        slug = model_name.lower().replace(" ", "_").replace("-", "_").replace(".", "_")
        cm_6x6 = np.zeros((len(EMOTIONS), len(EMOTIONS)), dtype=int)
        pred_labels = EMOTIONS + ["INVALID"]
        cm_full = np.zeros((len(EMOTIONS), len(pred_labels)), dtype=int)
        for t, p in zip(y_true, y_pred):
            ti = EMOTIONS.index(t)
            if p in EMOTIONS:
                cm_6x6[ti, EMOTIONS.index(p)] += 1
                cm_full[ti, EMOTIONS.index(p)] += 1
            else:
                cm_full[ti, len(EMOTIONS)] += 1
        pd.DataFrame(cm_6x6, index=EMOTIONS, columns=EMOTIONS).to_csv(tables_dir / f"confusion_matrix_6x6_{slug}.csv")
        pd.DataFrame(cm_full, index=EMOTIONS, columns=pred_labels).to_csv(tables_dir / f"confusion_matrix_full_{slug}.csv")

        # Top off-diagonal confusions
        off_diag = []
        for ti, t_emo in enumerate(EMOTIONS):
            for pi, p_emo in enumerate(pred_labels):
                if t_emo != p_emo and cm_full[ti, pi] > 0:
                    off_diag.append((cm_full[ti, pi], t_emo, p_emo))
        off_diag.sort(reverse=True)
        for rank, (cnt, t_emo, p_emo) in enumerate(off_diag[:8], 1):
            confusion_pairs_rows.append(
                {
                    "model": model_name,
                    "rank": rank,
                    "true_emotion": t_emo,
                    "pred_emotion": p_emo,
                    "count": int(cnt),
                    "rate_within_true_class": round(cnt / 20.0, 4),
                }
            )

        # Intensity breakdown (All clips & Expressive 5-emotion subset)
        for subset_name, sub_df in [("all_6_emotions", df), ("expressive_5_emotions_no_neutral", df[df["emotion"] != "neutral"])]:
            for level in INTENSITIES:
                ldf = sub_df[sub_df["intensity"] == level]
                if len(ldf) == 0:
                    continue
                l_acc = accuracy_score(ldf["emotion"], ldf["pred_emotion"])
                active_emos = sorted(ldf["emotion"].unique())
                _, _, lf1, _ = precision_recall_fscore_support(
                    ldf["emotion"], ldf["pred_emotion"], labels=active_emos, zero_division=0
                )
                intensity_rows.append(
                    {
                        "model": model_name,
                        "subset": subset_name,
                        "intensity": level,
                        "num_samples": len(ldf),
                        "accuracy": round(float(l_acc), 4),
                        "macro_f1": round(float(np.mean(lf1)), 4),
                    }
                )

        # Sex breakdown
        for sex in ["Male", "Female"]:
            sdf = df[df["sex"] == sex]
            s_acc = accuracy_score(sdf["emotion"], sdf["pred_emotion"])
            _, _, sf1, _ = precision_recall_fscore_support(
                sdf["emotion"], sdf["pred_emotion"], labels=EMOTIONS, zero_division=0
            )
            sex_rows.append(
                {
                    "model": model_name,
                    "sex": sex,
                    "num_samples": len(sdf),
                    "accuracy": round(float(s_acc), 4),
                    "macro_f1": round(float(np.mean(sf1)), 4),
                }
            )

    overall_df = pd.DataFrame(overall_rows)
    per_class_df = pd.DataFrame(per_class_rows)
    intensity_df = pd.DataFrame(intensity_rows)
    conf_pairs_df = pd.DataFrame(confusion_pairs_rows)
    sex_df = pd.DataFrame(sex_rows)

    overall_df.to_csv(tables_dir / "overall_metrics.csv", index=False)
    per_class_df.to_csv(tables_dir / "per_emotion_metrics.csv", index=False)
    intensity_df.to_csv(tables_dir / "intensity_metrics.csv", index=False)
    conf_pairs_df.to_csv(tables_dir / "top_confusions.csv", index=False)
    sex_df.to_csv(tables_dir / "gender_metrics.csv", index=False)

    return overall_df, per_class_df, intensity_df, conf_pairs_df, sex_df


def export_combined_and_cases(models: dict[str, pd.DataFrame], data_dir: Path, tables_dir: Path):
    model_names = list(models.keys())
    first_df = models[model_names[0]][
        [
            "sample_id",
            "audio_path",
            "original_filename",
            "emotion",
            "intensity",
            "sex",
            "actor_id",
            "sentence_id",
            "sentence_text",
            "duration_seconds",
            "group_id",
            "f0_mean_hz",
            "f0_mean_hz_sex_z",
            "f0_range_semitones",
            "f0_slope_hz",
            "f0_jitter_pct",
            "rms_mean_db",
            "rms_mean_db_sex_z",
            "dyn_range_db",
            "syllable_rate_hz",
            "syllable_rate_hz_sex_z",
            "pause_count",
            "pause_total_s",
            "spec_centroid_hz",
        ]
    ].copy()

    for mname, df in models.items():
        short = mname.lower().replace(" ", "_").replace("-", "_")
        sub = df[["sample_id", "pred_emotion", "is_correct", "confidence", "valid", "latency", "evidence", "raw_output"]].rename(
            columns={
                "pred_emotion": f"{short}_pred",
                "is_correct": f"{short}_correct",
                "confidence": f"{short}_conf",
                "valid": f"{short}_valid",
                "latency": f"{short}_latency_ms",
                "evidence": f"{short}_evidence",
                "raw_output": f"{short}_raw_output",
            }
        )
        first_df = first_df.merge(sub, on="sample_id", how="left")

    first_df.to_csv(tables_dir / "combined_predictions_120.csv", index=False)

    groups_df = pd.read_csv(data_dir / "same_sentence_groups.csv")
    groups_merged = groups_df[["group_id", "sample_id"]].merge(first_df, on=["group_id", "sample_id"], how="left")
    groups_merged = groups_merged.sort_values(["group_id", "emotion"])
    groups_merged.to_csv(tables_dir / "same_sentence_groups_comparison.csv", index=False)

    audit_df = pd.read_csv(data_dir / "evidence_audit_24.csv")
    audit_merged = audit_df[["sample_id"]].merge(first_df, on="sample_id", how="left")
    audit_merged.to_csv(tables_dir / "evidence_audit_24_merged.csv", index=False)

    return first_df, groups_merged, audit_merged


def _draw_cm_on_ax(ax, cm: np.ndarray, row_labels: list[str], col_labels: list[str], title: str):
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=20)
    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels(col_labels, rotation=30, ha="right", fontsize=10)
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=10)
    ax.set_title(title, fontsize=11.5, fontweight="bold", pad=10)
    ax.set_xlabel("Predicted Emotion", fontsize=10)
    ax.set_ylabel("True Emotion", fontsize=10)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            color = "white" if val >= 11 else ("#0F172A" if val > 0 else "#94A3B8")
            weight = "bold" if (i == j and val > 0) or val >= 5 else "normal"
            ax.text(j, i, str(val), ha="center", va="center", color=color, fontsize=10, fontweight=weight)
    return im


def plot_figures(
    models: dict[str, pd.DataFrame],
    overall_df: pd.DataFrame,
    per_class_df: pd.DataFrame,
    intensity_df: pd.DataFrame,
    figures_dir: Path,
):
    figures_dir.mkdir(parents=True, exist_ok=True)
    palette = ["#2563EB", "#EA580C", "#059669", "#7C3AED"]
    model_names = list(models.keys())
    n_models = len(model_names)

    # 1A. Individual 6x6 Confusion Matrix per model (as explicitly requested in 任务书 line 104: "每个模型一张（6×6）")
    for mname in model_names:
        df = models[mname]
        slug = mname.lower().replace(" ", "_").replace("-", "_").replace(".", "_")
        cm_6x6 = np.zeros((len(EMOTIONS), len(EMOTIONS)), dtype=int)
        invalid_cnt = 0
        for t, p in zip(df["emotion"], df["pred_emotion"]):
            ti = EMOTIONS.index(t)
            if p in EMOTIONS:
                cm_6x6[ti, EMOTIONS.index(p)] += 1
            else:
                invalid_cnt += 1

        row_acc = float((df["pred_emotion"] == df["emotion"]).mean()) * 100
        row_f1 = float(overall_df.loc[overall_df["model"] == mname, "macro_f1"].iloc[0]) * 100
        note = f" (Invalid/Unmapped: {invalid_cnt})" if invalid_cnt > 0 else ""

        fig_single, ax_s = plt.subplots(figsize=(6.2, 5.4), dpi=200)
        im_s = _draw_cm_on_ax(
            ax_s,
            cm_6x6,
            EMOTIONS,
            EMOTIONS,
            f"{mname} — 6x6 Confusion Matrix\nAcc: {row_acc:.1f}% | Macro-F1: {row_f1:.1f}%{note}",
        )
        fig_single.colorbar(im_s, ax=ax_s, fraction=0.046, pad=0.04, label="Count (n=20/row)")
        fig_single.tight_layout()
        fig_single.savefig(figures_dir / f"confusion_matrix_{slug}.png", bbox_inches="tight")
        plt.close(fig_single)

    # 1B. Side-by-side Confusion Matrices (including INVALID column if any invalid output occurred)
    fig, axes = plt.subplots(1, n_models, figsize=(6.3 * n_models, 5.4), dpi=200)
    if n_models == 1:
        axes = [axes]
    for idx, mname in enumerate(model_names):
        ax = axes[idx]
        df = models[mname]
        has_inv = (~df["valid"] | ~df["pred_emotion"].isin(EMOTIONS)).any()
        cols = EMOTIONS + (["INVALID"] if has_inv else [])
        cm = np.zeros((len(EMOTIONS), len(cols)), dtype=int)
        for t, p in zip(df["emotion"], df["pred_emotion"]):
            ti = EMOTIONS.index(t)
            pi = cols.index(p) if p in cols else len(EMOTIONS)
            cm[ti, pi] += 1
        row_acc = float((df["pred_emotion"] == df["emotion"]).mean()) * 100
        row_f1 = float(overall_df.loc[overall_df["model"] == mname, "macro_f1"].iloc[0]) * 100
        im = _draw_cm_on_ax(ax, cm, EMOTIONS, cols, f"{mname}\nAcc: {row_acc:.1f}% | Macro-F1: {row_f1:.1f}%")
        if idx > 0:
            ax.set_ylabel("")
    fig.colorbar(im, ax=axes, fraction=0.025, pad=0.03, label="Clip Count (per row = 20)")
    fig.suptitle("Confusion Matrices on CREMA-D 120 Balanced Set", fontsize=14, fontweight="bold", y=1.02)
    fig.savefig(figures_dir / "confusion_matrices_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Overall & Per-Emotion F1 Comparison
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.2), dpi=200, gridspec_kw={"width_ratios": [1.05, 1.8]})
    metrics_keys = ["accuracy", "macro_f1", "valid_json_rate"]
    metrics_labels = ["Accuracy", "Macro-F1", "JSON Valid Rate"]
    x1 = np.arange(len(metrics_keys))
    width = 0.72 / n_models
    for idx, mname in enumerate(model_names):
        row = overall_df[overall_df["model"] == mname].iloc[0]
        vals = [row[k] * 100.0 for k in metrics_keys]
        offset = (idx - (n_models - 1) / 2) * width
        bars = ax1.bar(x1 + offset, vals, width * 0.92, label=mname, color=palette[idx % len(palette)], alpha=0.9)
        for b, v in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(metrics_labels, fontsize=10)
    ax1.set_ylim(0, 112)
    ax1.set_ylabel("Percentage (%)")
    ax1.set_title("Overall Performance & JSON Format Validity", fontsize=12, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(frameon=True, fontsize=9)

    x2 = np.arange(len(EMOTIONS))
    for idx, mname in enumerate(model_names):
        sub = per_class_df[per_class_df["model"] == mname].set_index("emotion").loc[EMOTIONS]
        vals = (sub["f1"] * 100.0).tolist()
        offset = (idx - (n_models - 1) / 2) * width
        bars = ax2.bar(x2 + offset, vals, width * 0.92, label=mname, color=palette[idx % len(palette)], alpha=0.9)
        for b, v in zip(bars, vals):
            ax2.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(EMOTIONS, fontsize=10)
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("F1 Score (%)")
    ax2.set_title("Per-Emotion F1 Score (6 Classes, n=20 each)", fontsize=12, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(frameon=True, fontsize=9)

    fig.tight_layout()
    fig.savefig(figures_dir / "model_comparison_f1.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Intensity Breakdown & Latency Comparison
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 4.9), dpi=200, gridspec_kw={"width_ratios": [1.55, 1.0]})

    sub_int = intensity_df[intensity_df["subset"] == "all_6_emotions"]
    x_int = np.arange(len(INTENSITIES))
    int_labels = ["Low\n(n=25)", "Medium\n(n=25)", "High\n(n=25)", "Unspecified\n(n=45, incl. neutral)"]
    for idx, mname in enumerate(model_names):
        mdf = sub_int[sub_int["model"] == mname].set_index("intensity").loc[INTENSITIES]
        vals = (mdf["accuracy"] * 100.0).tolist()
        offset = (idx - (n_models - 1) / 2) * width
        bars = ax1.bar(x_int + offset, vals, width * 0.92, label=mname, color=palette[idx % len(palette)], alpha=0.9)
        for b, v in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5)
    ax1.axvline(2.5, color="#64748B", linestyle=":", linewidth=1.2)
    ax1.set_xticks(x_int)
    ax1.set_xticklabels(int_labels, fontsize=9.5)
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_title("Accuracy by Emotion Intensity (Unspecified Listed Separately)", fontsize=11.5, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(frameon=True, fontsize=9)

    lat_keys = ["latency_mean_ms", "latency_p50_ms", "latency_p95_ms"]
    lat_labels = ["Mean", "P50 (Median)", "P95"]
    x_lat = np.arange(len(lat_keys))
    max_lat = max(float(overall_df["latency_p95_ms"].max()), 100.0)
    for idx, mname in enumerate(model_names):
        row = overall_df[overall_df["model"] == mname].iloc[0]
        vals = [float(row[k]) for k in lat_keys]
        offset = (idx - (n_models - 1) / 2) * width
        bars = ax2.bar(x_lat + offset, vals, width * 0.92, label=mname, color=palette[idx % len(palette)], alpha=0.9)
        for b, v in zip(bars, vals):
            ax2.text(b.get_x() + b.get_width() / 2, v + max_lat * 0.02, f"{v:.0f}", ha="center", va="bottom", fontsize=8.5)
    ax2.set_xticks(x_lat)
    ax2.set_xticklabels(lat_labels, fontsize=10)
    ax2.set_ylim(0, max_lat * 1.18)
    ax2.set_ylabel("Inference Latency (ms / clip)")
    ax2.set_title("Single-Clip Inference Latency (NVIDIA A100-40GB)", fontsize=11.5, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(frameon=True, fontsize=9)

    fig.tight_layout()
    fig.savefig(figures_dir / "intensity_and_latency.png", bbox_inches="tight")
    plt.close(fig)


def main():
    root = Path(__file__).resolve().parents[1]
    data_dir = root / "data" / "cremad_eval_120_balanced"
    pred_dir = root / "results" / "predictions"
    tables_dir = root / "results" / "tables"
    figures_dir = root / "results" / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    setup_matplotlib_fonts()
    ref_df = pd.read_csv(data_dir / "reference.csv")
    ac_df = pd.read_csv(tables_dir / "acoustic_features_120.csv")

    models = load_predictions(pred_dir, ref_df, ac_df)
    if not models:
        raise RuntimeError(f"No prediction files found in {pred_dir}")

    overall_df, per_class_df, intensity_df, conf_pairs_df, sex_df = compute_metrics(models, tables_dir)
    export_combined_and_cases(models, data_dir, tables_dir)
    plot_figures(models, overall_df, per_class_df, intensity_df, figures_dir)

    print("=== Overall Metrics ===")
    print(overall_df.to_string(index=False))
    print("\n=== Per-Emotion Metrics ===")
    print(per_class_df.to_string(index=False))
    print("\n=== Top Confusions ===")
    print(conf_pairs_df.to_string(index=False))
    print("\n=== Intensity Metrics ===")
    print(intensity_df.to_string(index=False))
    print("\n=== Gender Metrics ===")
    print(sex_df.to_string(index=False))


if __name__ == "__main__":
    main()
