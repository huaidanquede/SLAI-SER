# CREMA-D 120 条 · 韵律提示词对照实验

> **[查看最终结果](final/)**。GPT 补跑后恢复到 120/120，三款 API 模型共 360 条均通过四字段校验。下方保留早期批次统计。

三款 API 模型各跑 120 条，共 360 条记录。三款使用同一份新版 [提示词](prompt.txt)，输出 `emotion`、`intensity`、`evidence` 和 `confidence`。音频逐条与[仓库中的参考清单](../../data/cremad_eval_120_balanced/reference.csv)核对 SHA-256。每次只发送 WAV 和统一提示词。

| 模型 | 新版 Accuracy | 新版 Macro-F1 | 合规输出 | 平均 / P95 | 请求尝试 | 费用估算 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GPT-Audio-1.5 | 24.17% (29/120) | 23.14% | 85/120 | 2,737 / 3,547 ms | 164 | US$0.40319 |
| Gemini 3.8 Flash | 33.33% (40/120) | 30.44% | 120/120 | 5,754 / 8,140 ms | 121 | US$0.15937 |
| Qwen3.8-Omni-Flash | 40.83% (49/120) | 39.72% | 120/120 | 1,947 / 2,813 ms | 120 | 待核对账单 |

新版所有样本都进入分类指标分母。无效输出计错。GPT 的 43 条首轮不合规输出全部补跑一轮，恢复 8 条，剩余 35 条计错。Gemini 补跑恢复 1 条。Qwen 首轮全部合规。平均延迟和 P95 基于最终选用的 HTTP 200 响应，包含网络耗时。Qwen 在 4090 的 Slurm 节点运行，GPT 和 Gemini 在 Windows 运行。API 费用沿用本次归档中的用量估算。

四字段新版提示词仅用于上表三款 API 模型。仓库的 [开放权重模型第二版](../../results_v2/) 已有 Qwen2.5-Omni-7B 和 MiniCPM-o 2.6 各 120 条结果，使用另一份 `anti_neutral` 提示词和三字段输出。因此四字段提示词下的两款开放权重模型成绩仍待补齐。Qwen3.8-Omni-Flash 是补充 API 参照。

## 复核文件

- [指标汇总](metrics.csv) · [六类 Precision / Recall / F1](per_emotion.csv) · [按参考强度分组](by_reference_intensity.csv) · [典型混淆](top_confusions.csv)
- [逐条预测 CSV](predictions.csv) · [逐条预测 JSONL](predictions.jsonl) · [运行参数](run_config.json) · [音频哈希](audio_hashes.json)
- [混淆矩阵 GPT](confusion_gpt-audio-1.5.png) · [混淆矩阵 Gemini](confusion_gemini-3.8-flash.png) · [混淆矩阵 Qwen](confusion_qwen3.8-omni-flash.png)
- [新旧提示词逐样本对照](paired_predictions.csv) · [对比指标](metrics_comparison.json) · [对比图](prompt_comparison.png)
- [声学证据核听覆盖](evidence_audit_coverage.csv)记录待人工评分的证据数量。当前质量分待核听。

新旧对比为固定 120 条上的探索性结果。新版同时修改声学判断步骤、`neutral` 规则和输出字段。Qwen 的对比图采用旧版首轮结果作为基线。若纳入旧版 s115 的单独补跑，旧版 Macro-F1 为 37.04%。
