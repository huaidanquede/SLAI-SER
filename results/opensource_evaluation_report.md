# 细粒度语音理解 —— 开源权重音频大模型评测与声学证据分析报告

> **评测范围**：任务书指定的两款开源 / 开放权重模型 `Qwen2.5-Omni-7B` 与 `MiniCPM-o 2.6`（全流程评测脚本与评估管线已预留 `GPT-Audio-1.5` 与 `Gemini 3.8 Flash` 同构接口，放入对应 JSONL 后可一键合并出四模型图表）。

---

## 一、实验设置与可复核参数记录（对应任务书 §4 & §6.2）

- **数据集**：`CREMA-D` 120 条性别与情绪强度均衡子集（六类情绪各 20 条，男女各 60 条，覆盖 91 位演员、12 种英文日常中性语义句子，总时长 295.0 秒）。
- **零样本隔离规则**：严格读取匿名清单 `data/cremad_eval_120_balanced/inference.jsonl`（仅含 `s001`–`s120` 与相对音频路径），不输入文本转写、原始文件名或参考标签，不微调、不针对测试标签调优提示词，每条音频单次推理（贪婪解码 `do_sample=False / sampling=False`）。
- **统一 Prompt**：完全使用 `任务书.md` 中 `## 统一prompt` 给定的英文指令与 JSON Schema。
- **硬件与环境记录**：

| 模型标识 | 本地权重路径 | 硬件设备 | 精度 / 注意力 | 框架版本 | 解码设置 |
|---|---|---|---|---|---|
| `Qwen2.5-Omni-7B` | `/mnt/vos-6d37s2q0/users/zqy/models/Qwen2.5-Omni-7B` | NVIDIA A100-SXM4-40GB | `bfloat16` / `sdpa` | `torch 2.9.1+cu128`, `transformers 4.57.6` | `do_sample=False`, `return_audio=False`, `max_new_tokens=256` |
| `MiniCPM-o 2.6` | `/mnt/vos-6d37s2q0/users/zqy/models/MiniCPM-o-2_6` | NVIDIA A100-SXM4-40GB | `bfloat16` / `sdpa` | `torch 2.7.1+cu126`, `transformers 4.51.3` | `sampling=False`, `generate_audio=False`, `init_audio=True`, `max_new_tokens=256` |

---

## 二、情绪分类效果与工程指标汇总（对应任务书 §6.1 & §6.2）

### 2.1 整体分类与输出规范 / 延迟开销

| 模型 | 样本数 | Accuracy | Macro-F1 | Macro-Precision | Macro-Recall | JSON 语法合法率 | 闭集字段有效率 (`valid`) | 平均延迟 (ms) | P50 延迟 (ms) | P95 延迟 (ms) | 自评置信度均值（正确 / 错误） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Qwen2.5-Omni-7B** | 120 | **30.83%** (37/120) | **26.45%** | 52.72% | 30.83% | 100.0% (120/120) | **95.00%** (114/120) | **1255.39** | 1268.53 | **1346.91** | 0.8000 (0.800 / 0.800) |
| **MiniCPM-o 2.6** | 120 | **20.00%** (24/120) | **11.53%** | 61.45% | 20.00% | 100.0% (120/120) | **93.33%** (112/120) | **1267.64** | 1264.75 | **1410.36** | 0.8225 (0.813 / 0.825) |

> **关键异常记录与成因发现（`"angry"` vs `"anger"` 闭集词性越界）**：
> 两款模型的纯 JSON 语法合法率均达 **100%（无空输出、无 Markdown 代码块包裹）**；所有无效预测（`Qwen2.5-Omni-7B` 共 **6 条**，`MiniCPM-o 2.6` 共 **8 条**）**100% 源于模型输出了形容词 `"angry"` 而非闭集规定的名词 `"anger"`**（受列表中 `happy / neutral / sad` 形容词词性同化影响）。按任务书规则，这 6 条与 8 条无效预测已严格记为错误（`INVALID`）；作为辅助诊断，若将 `"angry"` 映射回 `"anger"`，`Qwen2.5-Omni-7B` 的 `anger` 召回率将由 5.0% 升至 25.0%（整体 Accuracy 升至 34.17%），`MiniCPM-o 2.6` 整体 Accuracy 升至 22.50%。

### 2.2 六类情绪 Precision / Recall / F1 明细（每类 $n=20$）

| 情绪类别 | Qwen2.5-Omni-7B Precision | Qwen2.5-Omni-7B Recall | Qwen2.5-Omni-7B F1 | MiniCPM-o 2.6 Precision | MiniCPM-o 2.6 Recall | MiniCPM-o 2.6 F1 |
|---|---:|---:|---:|---:|---:|---:|
| `anger` | 100.00% | 5.00% | 9.52% | 100.00% | 5.00% | 9.52% |
| `disgust` | 0.00% | 0.00% | **0.00%** | 0.00% | 0.00% | **0.00%** |
| `fear` | 83.33% | 25.00% | **38.46%** | 50.00% | 5.00% | 9.09% |
| `happy` | 60.00% | 30.00% | **40.00%** | 100.00% | 5.00% | 9.52% |
| `neutral` | 22.99% | **100.00%** | 37.38% | 18.69% | **100.00%** | 31.50% |
| `sad` | 50.00% | 25.00% | **33.33%** | 100.00% | 5.00% | 9.52% |

---

## 三、差异与错误深度分析（对应任务书 §6.3）

### 3.1 典型情绪混淆模式：向 `neutral` 坍缩与同唤醒度跨效价混淆
1. **向 `neutral` 的系统性坍缩（首要混淆源）**：
   - **Qwen2.5-Omni-7B** 在 120 条音频中预测了 **87 条 `neutral`（72.5%）**，最典型混淆为 `disgust -> neutral`（17/20, 85%）、`sad -> neutral`（14/20, 70%）与 `happy -> neutral`（14/20, 70%）。
   - **MiniCPM-o 2.6** 预测了高达 **107 条 `neutral`（89.2%）**，最典型混淆为 `sad -> neutral`（19/20, 95%）与 `disgust -> neutral`（19/20, 95%）。
   - **机理剖析**：CREMA-D 全部 12 个句子（如 *"It's eleven o'clock."*、*"The surface is slick."*）在文本语义上均为日常中性陈述。`MiniCPM-o 2.6` 采用 `Whisper-medium`（ASR 语音转写导向编码器）提取音频表征，副语言韵律线索在对齐过程中被大幅平滑，即使提示词严令禁止依据文本内容推理，模型依然受隐式语义中性先验主导；而 `disgust` 常表现为语速放缓、低沉气泡音与拖音，两款开源模型均完全缺乏对该细粒度音质维度的判别力（Recall 均为 0%）。
2. **高唤醒情绪跨效价混淆（次要混淆源）**：
   - 当说话人音高与响度突破高阈值时，模型虽能脱离 `neutral`，但难以区分正负效价：例如 `Qwen2.5-Omni-7B` 将愤怒样本 `s035`、`s049` 及恐惧样本 `s028`、`s050` 误判为 `happy`，将恐惧样本 `s009` 之外的 `s003` 输出为 `"angry"`；`MiniCPM-o 2.6` 将恐惧样本 `s008`、`s021`、`s028` 与高兴样本 `s051` 输出为 `"angry"`，并将愤怒样本 `s118` 误判为 `fear`。这表明开源 7B/8B 模型主要感知粗粒度**唤醒度（Arousal：高音高/大音量 vs 平缓）**，而对**效价（Valence）与音质紧张度**分辨薄弱。

### 3.2 不同情绪强度表现（`Unspecified` 单列及结构消歧）

| 模型 | 统计范围 | Low ($n=25$) | Medium ($n=25$) | High ($n=25$) | Unspecified |
|---|---|---:|---:|---:|---:|
| **Qwen2.5-Omni-7B** | 全部六类情绪 Acc / Macro-F1 | 12.0% / 15.0% | 16.0% / 23.8% | **32.0% / 41.4%** | 48.9% / 20.8% ($n=45$) |
| **Qwen2.5-Omni-7B** | 五类非中性情绪 Acc / Macro-F1 | 12.0% / 15.0% | 16.0% / 23.8% | **32.0% / 41.4%** | **8.0% / 11.4%** ($n=25$) |
| **MiniCPM-o 2.6** | 全部六类情绪 Acc / Macro-F1 | 0.0% / 0.0% | 4.0% / 6.7% | 4.0% / 6.7% | 48.9% / 21.1% ($n=45$) |
| **MiniCPM-o 2.6** | 五类非中性情绪 Acc / Macro-F1 | 0.0% / 0.0% | 4.0% / 6.7% | 4.0% / 6.7% | **8.0% / 12.4%** ($n=25$) |

- **强度梯度对比**：`Qwen2.5-Omni-7B` 呈现出清晰的声学强度单调响应（`Low 12.0% -> Medium 16.0% -> High 32.0%`，High 档 Macro-F1 达 `41.43%`），证明其在情绪表达强烈时确实利用了声学线索；而 `MiniCPM-o 2.6` 在 Low 档为 `0.0%`，Medium/High 档仅 `4.0%`（且多条 High 档样本因输出 `"angry"` 损失了有效率）。
- **`Unspecified` 虚高假象消歧**：全集 `Unspecified`（45 条）包含全部 20 条 `neutral` 样本，模型因大量预测 `neutral` 获得 20/45 = 44.4% 的保底准确率；剔除 `neutral` 后（25 条非中性 Unspecified，覆盖其余 11 个句子），两款模型准确率均仅为 **8.0%**。

### 3.3 三组“相同文本、同一演员、六种不同情绪”配对分析

1. **`group_01`（男演员 1059，句子 `TSI`: *"The surface is slick."*，6 条）**：
   - 实测声学跨度极大：`neutral (s102)` 基频仅 `165.8 Hz`、响度 `-30.7 dB`；`anger (s118)` 基频飙升至 `287.4 Hz (+1.60z)`、响度 `-17.4 dB (+1.59z)`；`fear (s088)` 音域跨度高达 `24.5 半音`、语速最快 `4.46 Hz (+1.48z)`。
   - 模型表现：两款模型均成功命中声学最剧烈的 `s088 (fear)` 与基准 `s102 (neutral)`（各对 2/6）；但对同样具备高基频高响度的 `s118 (anger)`，`Qwen2.5-Omni-7B` 竟输出 `"steady pitch... neutral"`，而 `MiniCPM-o 2.6` 捕捉到高音高紧迫感却误归为 `fear`。其余 `happy (s011)`、`disgust (s083)`、`sad (s112)` 全部被两模型抹平为 `neutral`。
2. **`group_02`（女演员 1079，句子 `DFA`: *"Don't forget a jacket."*，6 条）**：
   - 实测声学：`fear (s050)` 响度最强 `-16.1 dB (+2.43z)`、语速极快 `6.36 Hz (+3.61z)`、基频 `359.7 Hz (+1.34z)`；`happy (s084)` 基频最高 `397.5 Hz (+1.73z)`；`neutral (s094)` 基频 `236.0 Hz`、响度 `-35.7 dB`。
   - 模型表现：两款模型均仅答对 `s094 (neutral)`（1/6）。在 `s050 (fear)` 上，`Qwen2.5-Omni-7B` 听出了高音高与快节奏，但将其解释为兴奋并误判为 `happy`；`MiniCPM-o 2.6` 则对全部 6 条（即使基频相差 160 Hz、响度相差 20 dB）一律给出 `neutral`！
3. **`group_03`（女演员 1061，句子 `MTI`: *"Maybe tomorrow it will be cold."*，6 条）**：
   - 实测声学：`anger (s078)` 音高跨度达 `23.0 半音`、响度 `-19.9 dB (+1.87z)`；`disgust (s099)` 拉长至 `4.27 秒`、含 3 处停顿共 `1.36 秒`、语速慢至 `1.88 Hz (-1.07z)`。
   - 模型表现：两款模型在该组 **6 条样本上 100% 全部输出 `neutral`**，且 `Qwen2.5-Omni-7B` 对 6 条截然不同的语音逐字复用了完全相同的证据句子（`"The speaker's voice has a steady pitch and rhythm, with no noticeable changes in loudness or speed."`），直观暴露了模型在较长陈述句上被文本平静语义锁死的局限。

### 3.4 代表性预测错误与模型意见分歧案例（5 例精选）

1. **`s002`（男声 High `anger`，*"It's eleven o'clock."*）—— 声学感知正确但闭集指令遵循失败**：
   - 实测 $F_0 = 339.3\text{ Hz }(+2.17z)$、响度 $-12.8\text{ dB }(+2.14z)$。两模型均精准听出怒吼特征（Qwen：*"high pitch and is quite loud, indicating anger"*；MiniCPM：*"Loud and forceful speech with a raised pitch"*），却双双在 `emotion` 字段填入 `"angry"` 导致闭集校验失败。
2. **`s012`（男声 High `sad`）—— 模型分歧：Qwen2.5-Omni 识别低沉慢速 vs MiniCPM-o 中性漏检**：
   - 实测响度极弱 $-41.1\text{ dB }(-1.24z)$、语速缓慢 $2.03\text{ Hz }(-0.80z)$、含 4 处停顿（1.00s）伴明显低频气泡音。`Qwen2.5-Omni-7B` 正确判为 `sad` 并给出吻合证据（*"low pitch and slow rhythm"*），而 `MiniCPM-o 2.6` 仍输出 *"calm and steady pitch with a moderate speech rate"* (`neutral`)。
3. **`s026`（男声 Unspecified `sad`，`1040_ITH_SAD_X.wav`）—— 反向分歧与 Qwen 声学幻觉**：
   - 实测极低音量 $-40.1\text{ dB }(-1.11z)$、低沉压抑嗓音。`MiniCPM-o 2.6` 全场唯一一次正确检出 `sad` 并准确描述 *"low pitch and slow speech rate, indicating a somber mood"*；反观 `Qwen2.5-Omni-7B` 误判为 `fear` 并编造 *"high pitch and is quite shaky"*，产生与实测低沉频谱相反的幻觉证据。
4. **`s028`（男声 High `fear`）—— 双模型高唤醒跨类分歧（`happy` vs `"angry"`）**：
   - 实测男性极高基频 $F_0 = 328.9\text{ Hz }(+2.06z)$、强响度 $+1.67z$。两款模型均敏锐捕捉到高基频激越状态，但 `Qwen2.5-Omni-7B` 归因于兴奋判为 `happy`，`MiniCPM-o 2.6` 归因于强硬发声输出 `"angry"`，双双错失 `fear` 的紧张惊恐特质。
5. **`s043`（女声 Low `happy`）—— “判断正确但半截解释套模板”**：
   - `Qwen2.5-Omni-7B` 正确预测 `happy`，其前半句 *"high pitch"* 与实测 $340.7\text{ Hz }(+1.14z)$ 吻合，但后半句惯性拼接 *"and a fast rhythm, indicating excitement"*，与该低强度样本偏慢的真实语速（$2.44\text{ Hz}, -0.48z$）不符。

---

## 四、声学证据真实性核查（对应任务书 §6.4，24 条 × 2 模型 = 48 条）

依据 `evidence_audit_24.csv`（六类各 4 条、男女均衡、覆盖四档强度）结合实测声学指标与波形/基频核验按 **0 分（不符）/ 1 分（笼统）/ 2 分（具体且吻合）** 逐条评定（完整逐条打分见 `results/tables/evidence_audit_24_scored.csv`）：

| 模型 | 核查条数 | 0 分（不符） | 1 分（笼统） | 2 分（具体且吻合） | 平均证据得分（满分 2.0） | 全集证据去重唯一句数（/120） | 预测正确样本中证据 ≤1 分比例 | 预测错误/违规但证据得 2 分条数 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Qwen2.5-Omni-7B** | 24 | 13 (54.2%) | 8 (33.3%) | 3 (12.5%) | **0.58 / 2.00** | **12 句** (10.0%) | **5 / 7 (71.4%)** | 1 条 (`s002`) |
| **MiniCPM-o 2.6** | 24 | 15 (62.5%) | 6 (25.0%) | 3 (12.5%) | **0.50 / 2.00** | **54 句** (45.0%) | **4 / 5 (80.0%)** | 2 条 (`s002, s008`) |

### 核心机制结论：“先定标签、后套声学模板”与过度自信
1. **严重的“先标签后模板（Post-hoc Stereotyped Rationalization）”现象**：
   `Qwen2.5-Omni-7B` 在 120 条语音上仅生成了 **12 种**不重复的证据句（其中 83 条几乎一字不差地复读 *"steady pitch and rhythm, with no noticeable changes in loudness or speed/speech rate"*）。在核查集的 7 条预测正确样本中，有 **5 条（71.4%）** 仅得 1 分（如 4.77 秒含 5 次停顿的 `s004` 仍套用无停顿无变化模板；低强度慢速高兴 `s043` 套用快节奏模板），直接证实模型往往是**根据预测出的情绪类别反向生成刻板声学套话**，而非忠实描述当前音频片段的细粒度声学轨迹。
2. **置信度完全缺乏校准（Confidence Uncalibration）**：
   `Qwen2.5-Omni-7B` 全部 120 条样本置信度恒定输出 `0.8`（正确与错误均值均为 `0.800`）；`MiniCPM-o 2.6` 仅在 `0.8` 与 `0.9` 间取值，甚至在预测错误样本上的平均置信度（`0.825`）略高于预测正确样本（`0.8125`）。

---

## 五、5–6 页展示 PPT 结构与核心内容编排建议（对应任务书 §6.5）

为方便团队合入闭源 API（`GPT-Audio-1.5`、`Gemini 3.8 Flash`）结果直接制作最终 5–6 页汇报 PPT，建议采用以下版面结构：

- **第 1 页：任务背景、零样本实验设置与评测基准**
  - 核心问题：音频大模型是“听声辨情”还是“看词猜情 + 套话解释”？
  - 统一设置：CREMA-D 120 条性别/强度均衡集、匿名输入 + 官方统一英文 Prompt、四模型同构 JSON 输出与异常计错规则。
- **第 2 页：整体分类性能、JSON 规范性与推理延迟对比**
  - 配图：`results/figures/model_comparison_f1.png` + `results/figures/intensity_and_latency.png` 右半图。
  - 要点：展示 Accuracy / Macro-F1、六类情绪 F1 分布（突出 `disgust` 盲区与 `neutral` 偏置），以及开源模型 `"angry"` vs `"anger"` 闭集词性越界现象（JSON 语法 100% 合法但闭集有效率 95.0% / 93.3%）。
- **第 3 页：混淆矩阵与情绪强度敏感度分析**
  - 配图：`results/figures/confusion_matrices_comparison.png` + `results/figures/intensity_and_latency.png` 左半图。
  - 要点：对比向 `neutral` 坍缩程度（Qwen 72.5% vs MiniCPM 89.2%，结合 Whisper ASR 编码器机理阐释）、高唤醒跨效价混淆，以及 `Qwen2.5-Omni-7B` 在 Low -> Medium -> High（12% -> 16% -> 32%）上的声学强度响应与 `Unspecified` 样本构成消歧。
- **第 4 页：同句异情绪（3 组）与典型分歧/错误案例实证**
  - 配图：`results/figures/same_sentence_group_01.png`（及 `group_02/03` 汇总小表）。
  - 要点：用实测 $F_0$ 与 RMS 轨迹直观展示同一演员同一句话在六种情绪下的显著声学差异，对比模型在 `s088 (fear)`、`s002 (anger)`、`s012 / s026 (sad)`、`s028 (fear)` 上的得失。
- **第 5 页：24 条音频声学证据真实性核查（0 / 1 / 2 分）**
  - 配图：`results/figures/evidence_quality_comparison.png` + `results/figures/prediction_and_confidence_distribution.png`。
  - 要点：揭示“预测正确但解释笼统套模板”（Qwen 120 条仅 12 种证据句、71.4% 正确样本证据 ≤1 分）与自评置信度失真（恒定 0.80 / 错误样本反而更高）。
- **第 6 页：模型局限性归纳与细粒度语音理解启示**
  - 四大局限归纳：① 语义中性先验压制副语言韵律（尤见于 ASR 导向编码器）；② 粗粒度唤醒度感知强于细粒度效价与音质（如气泡音/厌恶重音）感知；③ 声学解释存在显著“先判标签、后生成刻板套话”解耦现象；④ 闭集指令词性与数值置信度校准能力不足。
