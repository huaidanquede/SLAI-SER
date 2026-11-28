# CREMA-D 最终评估 · 新版韵律提示词

三款 API 模型各完成 120 条，共 360 条合规预测。每款模型的 120 个样本 ID 和 WAV SHA-256 都与参考清单一致。三款使用同一份[提示词](data/prompt.txt)，要求输出 `emotion`、`intensity`、`evidence` 和 `confidence`。

| 模型 | Accuracy | Macro-F1 | 合规预测 | 请求尝试 | 平均 / P95 延迟 | 费用估算 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GPT-Audio-1.5 | 30.83%（37/120） | 25.72% | 120/120 | 306 | 2,944 / 4,047 ms | US$0.73589 |
| Gemini 3.8 Flash | 33.33%（40/120） | 30.44% | 120/120 | 121 | 5,754 / 8,140 ms | US$0.15937 |
| Qwen3.8-Omni-Flash | 40.83%（49/120） | 39.72% | 120/120 | 120 | 1,947 / 2,813 ms | 待核实 |

GPT 保留原有合规输出，只补跑格式失败的样本，每条采用首个通过四字段校验的响应。23 条最终预测来自将提示词放在 WAV 前面的补跑，提示词文本和 WAV 字节保持一致。请求尝试数包含补跑和传输重试。延迟基于最终采用的 HTTP 200 响应。P95 采用最近秩法。费用以实际账单为准。

Qwen3.8-Omni-Flash 为补充 API 参照。Qwen2.5-Omni-7B 和 MiniCPM-o 2.6 的 [`anti_neutral` 三字段实验](../../../results_v2/)属于另一份提示词。两款开放权重模型在本次四字段提示词下的结果仍未纳入。

## 结果文件

- [最终评估工作簿](<CREMA-D_最终评估.xlsx>) · [指标汇总](tables/metrics.csv) · [分情绪指标](tables/per_emotion.csv) · [按参考强度分组](tables/by_intensity.csv)
- [逐条预测 CSV](tables/predictions.csv) · [逐条预测 JSONL](data/predictions.jsonl) · [模型版本与请求参数](data/model_versions_parameters.json)
- [结果对比图](figures/model_results.png) · 混淆矩阵 [GPT](figures/confusion_gpt-audio-1.5.png) / [Gemini](figures/confusion_gemini-3.8-flash.png) / [Qwen](figures/confusion_qwen3.8-omni-flash.png)
- [三组同句异情绪](tables/same_sentence_predictions.csv) · [三条错分或分歧案例](tables/error_cases.csv) · [核听覆盖图](figures/evidence_audit.png)

声学证据抽查覆盖六类各四条音频，共 72 条匿名证据，0–2 分待人工核听。

## 复核

在本目录运行 `python code/verify_results.py`。脚本核对统一提示词、推理清单、仓库参考标签、360 条最终逐条输出及指标表。逐次调用统计采用实验归档汇总，发布的逐条表保留最终选用的模型输出原文。Excel 工作簿为归档快照。
