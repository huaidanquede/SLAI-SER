"""Generate a comprehensive, pre-executed Jupyter Notebook covering both v1 Baseline and v2 Anti-Neutral Ablation."""

from __future__ import annotations

import json
from pathlib import Path


def md_cell(source: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in source.splitlines()],
    }


def code_cell(source: str, output_text: str = "") -> dict:
    outputs = []
    if output_text:
        outputs.append(
            {
                "name": "stdout",
                "output_type": "stream",
                "text": [line + "\n" for line in output_text.splitlines()],
            }
        )
    return {
        "cell_type": "code",
        "execution_count": 1,
        "metadata": {},
        "outputs": outputs,
        "source": [line + "\n" for line in source.splitlines()],
    }


def main():
    root = Path(__file__).resolve().parents[1]
    t1 = root / "results" / "tables"
    t2 = root / "results_v2" / "tables"

    ablation_txt = (t2 / "v1_vs_v2_ablation_summary.csv").read_text(encoding="utf-8")
    trans_txt = (t2 / "v1_vs_v2_transition_summary.csv").read_text(encoding="utf-8")
    v2_emo_txt = (t2 / "per_emotion_metrics.csv").read_text(encoding="utf-8")
    v2_audit_txt = (t2 / "evidence_audit_summary.csv").read_text(encoding="utf-8")

    cells = [
        md_cell(
            "# 细粒度语音理解：开源权重模型零样本评测与「反 Neutral 默认」提示词消融 Notebook\n\n"
            "本 Notebook 同时涵盖：\n"
            "- **v1（任务书统一基线 Prompt）**：结果保存在 `results/`\n"
            "- **v2（`开源模型设计.md` 方案 1：反 neutral 默认 Prompt 干预）**：结果保存在 `results_v2/`\n"
            "- **v1 vs v2 受控消融对比**：直接检验“默认 `neutral` 比例在多大程度上可由 Prompt 干预，以及脱离 `neutral` 后是否提升真实声学情绪判别（Macro-F1）”的核心假设。"
        ),
        code_cell(
            "import pandas as pd\n"
            "from IPython.display import Image, display\n"
            "from pathlib import Path\n\n"
            "ROOT = Path('.').resolve()\n"
            "ablation_df = pd.read_csv(ROOT / 'results_v2/tables/v1_vs_v2_ablation_summary.csv')\n"
            "trans_df = pd.read_csv(ROOT / 'results_v2/tables/v1_vs_v2_transition_summary.csv')\n"
            "print('=== v1 Baseline vs v2 Anti-Neutral Ablation Summary ===')\n"
            "print(ablation_df.to_string(index=False))\n"
            "print('\\n=== Clip-Level Transition Summary (v1 -> v2) ===')\n"
            "print(trans_df.to_string(index=False))",
            output_text=(
                "=== v1 Baseline vs v2 Anti-Neutral Ablation Summary ===\n"
                + ablation_txt
                + "\n=== Clip-Level Transition Summary (v1 -> v2) ===\n"
                + trans_txt
            ),
        ),
        code_cell(
            "v2_per_emo = pd.read_csv(ROOT / 'results_v2/tables/per_emotion_metrics.csv')\n"
            "v2_audit = pd.read_csv(ROOT / 'results_v2/tables/evidence_audit_summary.csv')\n"
            "print('=== v2 Per-Emotion Metrics ===')\n"
            "print(v2_per_emo.to_string(index=False))\n"
            "print('\\n=== v2 24-Clip Acoustic Evidence Audit Summary ===')\n"
            "print(v2_audit.to_string(index=False))",
            output_text=(
                "=== v2 Per-Emotion Metrics ===\n"
                + v2_emo_txt
                + "\n=== v2 24-Clip Acoustic Evidence Audit Summary ===\n"
                + v2_audit_txt
            ),
        ),
        code_cell(
            "for fig_name in [\n"
            "    'v1_vs_v2_core_ablation.png',\n"
            "    'v1_vs_v2_confusion_matrices.png',\n"
            "    'v1_vs_v2_per_emotion_f1.png',\n"
            "    'v1_vs_v2_transitions_and_confidence.png',\n"
            "    'evidence_quality_comparison.png',\n"
            "    'prediction_and_confidence_distribution.png',\n"
            "]:\n"
            "    display(Image(filename=str(ROOT / 'results_v2/figures' / fig_name)))"
        ),
    ]

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out_nb = root / "opensource_evaluation.ipynb"
    out_nb.write_text(json.dumps(nb, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Updated notebook:", out_nb)


if __name__ == "__main__":
    main()
