# 基于 emotion2vec+ 的语音情绪识别实验与系统实现报告

## 摘要

本报告记录一个仅使用音频输入的语音情绪识别项目，涵盖研究背景、细粒度情绪识别问题、前期 MER-Caption 实验、CREMA-D 固定类别评测、逐条结果、指标汇总、混淆矩阵、声学证据核听与浏览器演示。当前交付的实验采用官方 `iic/emotion2vec_plus_base` 分类权重，对 CREMA-D 的 7,442 条语音逐条执行推理，并计算六类别 WAF、WA、UA 和 Macro-F1。本项目没有使用 CREMA-D 标签更新模型参数。

实验结果为 WAF 0.8670、WA 0.8671、UA 0.8700、Macro-F1 0.8667，共 6,453 条预测正确、989 条预测错误。官方分类头具有九种输出，预测为 CREMA-D 六类之外的 `surprised`、`other` 或 `<unk>` 时，评测将其映射为 `out_of_set` 并计为错误。完整预测和混淆矩阵均已导出。声学证据窗口使用短时均方根电平选择，供听者定位可能便于核听的片段。

这些分数应理解为**现有权重在本份 CREMA-D 全集上的直接评测结果**。emotion2vec+ 的公开模型说明称 seed 模型使用 EmoBox 的学术语音数据训练，而 EmoBox 收录 CREMA-D。现有资料不足以确定本次评测样本是否参与过所用权重的开发过程，因此不能据此宣称样本严格独立或获得了严格的零样本泛化结果。 [emotion2vec+ 模型卡](https://modelscope.cn/models/iic/emotion2vec_plus_base) · [EmoBox](https://github.com/emo-box/EmoBox)

**关键词**：语音情绪识别、emotion2vec+、CREMA-D、预训练模型评测、混淆矩阵、声学核听、网页演示

## 目录

1. 项目目标与实验边界
2. 数据集与标签
3. 模型、输入和预测
4. 工程结构与依赖
5. 离线评测代码详解
6. 逐条预测记录
7. 指标定义与实现
8. 混淆矩阵与实验结果
9. 声学证据与核听
10. 在线 Demo 实现
11. 部署与复现
12. 实验结论和局限
13. 附录：细粒度语音情绪识别研究梳理

---

## 1. 项目目标与实验边界

### 1.1 任务定义

语音情绪识别（Speech Emotion Recognition，SER）根据声音信号推测说话片段所表达的情绪状态。当前交付的 CREMA-D 实验使用音频文件及其文件名中的表演情绪标签，执行单标签分类。每条音频得到一个官方模型预测类别、一组类别分数、一个正确性判断和一个声学核听区间。

实验无需训练新分类头。项目调用官方 emotion2vec+ 分类模型，音频在本地解码并重采样后进入模型。整个项目运行流程没有接入 LLM，也没有将文本描述或视频作为推理输入。

### 1.2 两条工作路径

本项目经历了两个不同任务设置，阅读指标时应先确认对应路径。

| 项目 | 前期 MER-Caption 探索 | 当前 CREMA-D 交付实验 |
|---|---|---|
| 音频输入 | 从视频或数据包获取的音频 | CREMA-D `AudioWAV` |
| 标签 | 开放词汇片段级多标签 | 六种文件名表演情绪 |
| 骨干 | `iic/emotion2vec_base` | `iic/emotion2vec_plus_base` |
| 分类头 | 项目训练的注意力统计池化与分类头 | 官方已训练分类头 |
| 训练状态 | 冻结骨干，训练任务头 | 本项目不再训练 |
| 输出 | 多个标签及其 sigmoid 分数 | 九类模型分数与一个最高分类 |
| 证据 | 项目注意力池化权重及窗口 | 波形 RMS 窗口及核听切片 |
| 正式结果 | 支持度筛选后的词表内多标签结果 | 六类别单标签结果 |

前期选中的 MER 实验采用训练集中最小支持数为 50 的词表，得到 461 个类别。该运行的验证 WAF 约 0.12975，测试 WAF 约 0.08713，测试集词表内标签集合完全匹配数为 0 / 1,200。这些数字属于该模型、词表、划分和阈值口径，不能与本报告的 CREMA-D 单标签分数直接比较。MER 实验中的注意力池化和训练设置详见附录及原项目实现。 [MER 配置](configs/mer_caption_support50_global.yaml) · [模型实现](src/model.py) · [训练代码](train.py)

### 1.3 完成内容与拟开展内容

已完成 CREMA-D 的模型推理、逐条 JSONL、指标汇总、混淆矩阵、类别数量图、置信度图、短时能量核听窗口和音频切片。已有网页支持上传音频、麦克风采集、概率展示、波形和短时能量曲线，并在低电平或语音不足时停止情绪预测。

附录中关于 eGeMAPS、WavLM、HuBERT、不同池化和显式时间定位的内容属于研究背景或可选对照，不应在当前报告结果表中写成已执行实验。当前 CREMA-D 评测脚本没有生成 PR 曲线、F0 曲线、谱图、训练曲线、模型帧级注意力或 UMAP 图。

---

## 2. CREMA-D 数据集与标签

### 2.1 数据集概况

CREMA-D 是由演员表达不同情绪并通过众包进行感知评价的语料。数据集包含 91 位演员、7,442 条原始片段，覆盖 anger、disgust、fear、happy、neutral 和 sad 六类，以及不同表演强度。演员使用有限数量的固定语句，片段还提供音频、视频及相关评价资料。本实验只读取 WAV 音频和文件名编码出的表演情绪。 [CREMA-D 官方仓库](https://github.com/CheyneyComputerScience/CREMA-D) · [CREMA-D 数据集论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC4313618/)

所用服务器路径如下。

```text
/share/home/yuan/speach2vec/data/CREMA-D/
├── AudioWAV/                # 7,442 个 WAV 音频文件
├── cremad.zip               # 下载的音频归档
├── SentenceFilenames.csv
└── VideoDemographics.csv
```

音频从 Kaggle 的 `ejlok1/cremad` 归档获取。下载归档进行了 ZIP 完整性检查，解压后确认 7,442 个 WAV、91 个演员编号。压缩包 SHA-256 为 `86091616af4b388b306b0c68c38c95023e9064aa4a704768663f368e7b87ca87`。官方仓库使用 Git LFS，普通源码 ZIP 内的 LFS 指针不等同于完整音频。 [Kaggle 数据副本](https://www.kaggle.com/datasets/ejlok1/cremad) · [CREMA-D 官方仓库](https://github.com/CheyneyComputerScience/CREMA-D)

### 2.2 文件名解析

示例 `1001_DFA_ANG_XX.wav` 的字段如下。

| 片段 | 含义 |
|---|---|
| `1001` | 演员 ID |
| `DFA` | 语句代码 |
| `ANG` | 表演情绪代码 |
| `XX` | 强度代码 |

脚本的 `FILENAME_RE` 解析以上字段，`EMOTION_CODES` 将情绪代码映射到模型标签。`1040_ITH_SAD_X.wav` 使用单字符 `X` 强度后缀，因此项目允许一个或多个字母作为强度代码。首次全量评测时旧正则遗漏了该条，之后已修订并补跑。正式结果包含该条样本。

| CREMA-D 文件名 | 真值标签 | 支持数 |
|---|---|---:|
| `ANG` | `angry` | 1,271 |
| `DIS` | `disgusted` | 1,271 |
| `FEA` | `fearful` | 1,271 |
| `HAP` | `happy` | 1,271 |
| `NEU` | `neutral` | 1,087 |
| `SAD` | `sad` | 1,271 |
| 合计 | | 7,442 |

![CREMA-D 各情绪类别样本数](crema_d_ser/report_figures/class_distribution.png)

### 2.3 标签来源

文件名表示演员被要求表达的情绪。CREMA-D 同时提供观众只听音频、只看视频和视听联合的评价数据，而当前评测没有读取这些众包投票。因此这里的 `true_label` 应描述为**目标表演情绪标签**。如果观众听到的感受与演员目标不同，需要借助众包投票或人工核听进一步分析。

---

## 3. 模型、输入和预测

### 3.1 模型来源

项目使用阿里 FunASR / ModelScope 的 `iic/emotion2vec_plus_base`。官方模型输出九种标签：

```text
angry, disgusted, fearful, happy, neutral,
other, sad, surprised, <unk>
```

模型以语音为输入，经预训练声学表征与官方分类投影后给出各类别分数。脚本使用 `granularity="utterance"` 和 `extract_embedding=False`，目的是获取整段分类结果。当前分类推理不输出项目训练得到的注意力权重。 [官方模型卡](https://modelscope.cn/models/iic/emotion2vec_plus_base)

在本服务器上，分类权重读取自：

```text
/share/home/yuan/.cache/modelscope/models/iic--emotion2vec_plus_base/snapshots/master
```

网页 Demo 还使用 FunASR FSMN VAD 判断声音片段中是否有足够语音。VAD 用来判断是否进入情绪识别流程，情绪结果由 emotion2vec+ 分类器产生。

### 3.2 单条预测

对模型输出九维分数向量 `p`，代码选择最大分数对应的原始标签：

\[
\hat y = \underset{c \in C_{model}}{\operatorname{argmax}}\; p_c
\]

预测标签属于 CREMA-D 六类时保留，属于其他输出时映射为 `out_of_set`。代码保留九类原始分数和映射前的类别，因此逐条记录可以追溯 `out_of_set` 的具体来源。本次 10 条 `out_of_set` 包含 9 条 `surprised` 与 1 条 `<unk>`。

### 3.3 结果分数的解释

官方分类器输出经过归一化的类别分数。高分表示模型在其候选输出中的相对偏好，不能自动等价为经过校准的真实正确概率。本次结果中，有 6,021 条样本最高分至少为 0.99，其中 402 条预测错误。网页中显示接近 100% 的分数时，也应结合输入质量、类别定义和核听结果判断。

---

## 4. 工程结构与依赖

### 4.1 文件结构

本地整理后的代码位于 `crema_d_ser/`，服务器位置为 `/share/home/yuan/speach2vec/crema_d_ser/`。

```text
speach2vec/
├── crema_d_ser/
│   ├── evaluate.py          # CREMA-D 评测和结果导出
│   ├── demo.py              # Flask API、模型推理、VAD 门控
│   ├── requirements.txt     # 引用父项目依赖文件
│   ├── README.md            # 工程使用说明
│   ├── report_figures/      # 本报告使用的结果图
│   └── web/
│       ├── index.html       # 页面结构
│       ├── app.js           # 交互、上传、绘图、请求
│       ├── capture.js       # AudioWorklet 麦克风采样
│       └── style.css        # 页面样式
├── data/CREMA-D/AudioWAV/   # 已下载数据
└── outputs/cremad_eval/     # 正式评测交付物
```

`crema_d_ser/requirements.txt` 当前内容是 `-r ../requirements.txt`，因此安装依赖时需要保留父目录的 `requirements.txt`。该工程使用父项目的环境文件，但 `evaluate.py` 和 `demo.py` 不导入原 MER 的 `src` 模块。代码入口、数据和输出路径均可分别指定。

### 4.2 主要库

| 库 | 项目用途 |
|---|---|
| Python 3.10+ | 程序运行 |
| PyTorch | 推理设备和张量运行 |
| FunASR、ModelScope | 加载官方情绪识别模型和 VAD |
| NumPy、SciPy | 波形、数值处理和重采样 |
| soundfile | WAV 读取和核听片段导出 |
| pandas | 清单和 CSV 输出 |
| scikit-learn | Precision、Recall、F1 和混淆矩阵 |
| matplotlib | 混淆矩阵、类别分布和置信度图 |
| tqdm | 显示批量评测进度 |
| Flask | 网页及推理 API |

服务器使用 Conda 环境 `/share/home/yuan/.conda/envs/survey`。运行时应确认 Python 来自该环境，尤其是在 Slurm 作业内。正式作业 89422 在 `gpu2node` 的 `gpu02` 上完成主体推理，作业 89423 补跑特殊文件名样本并重新汇总。

---

## 5. 离线评测代码详解

### 5.1 处理流程

```mermaid
flowchart TD
    A[CREMA-D AudioWAV] --> B[递归扫描 WAV]
    B --> C[解析演员 ID、语句、情绪和强度]
    C --> D[生成 cremad_manifest.csv]
    D --> E[读取完整音频、转单声道、重采样到 16 kHz]
    E --> F[官方 emotion2vec+ 句级分类]
    F --> G[记录九类分数与最高分类]
    G --> H[映射六类或 out_of_set]
    H --> I[写入 predictions_detailed.jsonl]
    E --> J[搜索 1.5 秒 RMS 最大窗口]
    J --> I
    I --> K[整体和逐类指标]
    I --> L[混淆矩阵、类别图、置信度图]
    I --> M[高分正确样本与错例核听切片]
```

### 5.2 输入清单

`manifest(audio_dir)` 递归扫描 `.wav`，对能够匹配文件名规则的文件生成一行记录，字段包括 `actor`、`sentence`、`emotion`、`level`、`utt_id`、`audio_path` 和 `true_label`。清单按 `utt_id` 排序，写到 `cremad_manifest.csv`。

扫描函数会跳过不匹配命名规则的 WAV。因此复核数据完整性时，应比较磁盘 WAV 数、清单记录数和预测行数。本次三者均为 7,442。CSV 含表头，所以 `wc -l cremad_manifest.csv` 为 7,443。

### 5.3 音频读取和预处理

`load_audio(path)` 使用 `soundfile.read(..., dtype="float32", always_2d=True)` 读取音频，按声道求平均得到单声道；若采样率与 16,000 Hz 不同，使用 `scipy.signal.resample_poly` 进行重采样。脚本对数值应用 `np.nan_to_num`，随后将数组交给模型。

离线评测使用完整文件音频，不经过网页的语音门控，也不使用网页默认的 3 秒截断。CREMA-D 原始采样率和时长以文件为准，模型统一接收 16 kHz 浮点波形。

### 5.4 模型加载与逐条执行

脚本依据 `--device` 选择设备，`auto` 优先使用可见 CUDA，否则使用 CPU。`--model-local-path` 非空时通过该目录加载，否则使用 `--model` 指定的 ModelScope 模型名。模型只在一次评测进程中加载一次，随后对清单逐条调用：

```python
result = model.generate(
    input=waveform,
    granularity="utterance",
    extract_embedding=False,
    disable_pbar=True,
)
```

`run_inference` 解析模型 `labels` 与 `scores`，去除中文/英文复合标签中的前缀，检查输出维度和有限性，选择分数最大类别，构造 `probabilities` 和 `confidence`。预测完成后逐行写入 JSONL 并刷新文件。

### 5.5 断点续跑和新实验

默认 `--resume` 从已有 `predictions_detailed.jsonl` 读取 `utt_id`，同名样本直接复用已保存记录，随后根据当前清单重新汇总指标。当前代码以样本 ID 为复用依据，**不会校验模型权重、音频内容或证据窗口参数是否与已有记录一致**。切换模型、参数或数据时，应指定新的输出目录，保证一组结果对应一套设置。

`--no-resume` 会忽略已有记录，但目前仍以追加方式打开 JSONL。若在原输出目录使用，文件可能出现重复行。全新重跑应使用一个尚未使用的新目录，例如 `outputs/cremad_eval_fresh`。异常中断若留下不完整 JSON 行，恢复前需要检查文件末尾。

### 5.6 命令参数

| 参数 | 默认值 | 功能 |
|---|---|---|
| `--data-root` | `data/CREMA-D` | 数据根目录 |
| `--audio-dir` | 根目录下 `AudioWAV` | 指定音频目录 |
| `--zip` | 空 | 先将 ZIP 解压到数据根目录 |
| `--output-dir` | `outputs/cremad_eval` | 保存结果 |
| `--model` | `iic/emotion2vec_plus_base` | 自动下载或缓存的模型名 |
| `--model-local-path` | 空 | 本地模型目录，优先于模型名 |
| `--device` | `auto` | `cpu`、`cuda:0` 或自动选择 |
| `--limit` | 空 | 从选定起点起仅处理前 N 条 |
| `--start` | 0 | 排序清单的起始位置 |
| `--resume` / `--no-resume` | `--resume` | 是否读取现有逐条结果 |
| `--evidence-window-sec` | 1.5 | 核听窗口长度 |
| `--evidence-hop-sec` | 0.01 | 搜索步长，单位秒 |
| `--export-clips` | 关闭 | 输出核听 WAV |
| `--top-n` | 10 | 正确和错误样本各最多选多少条 |
| `--seed` | 42 | NumPy 随机种子 |

完整实验使用 `--export-clips --top-n 20`。`--limit` 适合检查程序流程，所得指标只针对所选文件；特别是某类没有支持样本时，本脚本仍将该类零分计入六类 UA 和 Macro-F1。

---

## 6. 逐条预测交付

### 6.1 JSONL 文件

`outputs/cremad_eval/predictions_detailed.jsonl` 每行是一条独立 JSON 对象，适合增量写入、筛选和追踪。正式结果包含 7,442 条，每个 `utt_id` 唯一。

```json
{
  "utt_id": "1001_DFA_ANG_XX",
  "audio_path": "/share/home/yuan/speach2vec/data/CREMA-D/AudioWAV/1001_DFA_ANG_XX.wav",
  "actor_id": "1001",
  "true_label": "angry",
  "pred_label": "angry",
  "mapped_pred_label": "angry",
  "is_correct": true,
  "confidence": 1.0,
  "probabilities": {"angry": 1.0, "disgusted": 0.0},
  "top_evidence_window": {
    "start_sec": 0.1,
    "end_sec": 1.6,
    "energy_mass": 0.0143,
    "rms_dbfs": -21.99,
    "evidence_type": "short_time_rms_energy"
  }
}
```

以上为缩写示例，实际 `probabilities` 包含九个输出类别，浮点数保留模型实际输出精度。

| 字段 | 含义 |
|---|---|
| `utt_id` | 语音文件不带扩展名的 ID |
| `audio_path` | 评测服务器上的原始音频绝对路径 |
| `actor_id` | 演员 ID |
| `true_label` | 根据文件名解析的表演情绪 |
| `pred_label` | 模型九类中的最高分类 |
| `mapped_pred_label` | 六类原样保留，其他输出映射为 `out_of_set` |
| `is_correct` | 映射后的预测是否与真值相同 |
| `confidence` | 九类中的最高分数 |
| `probabilities` | 九类原始模型分数 |
| `top_evidence_window` | RMS 最大核听窗口及其测量值 |

例如 `1001_DFA_SAD_XX` 的表演标签为 `sad`，模型预测为 `neutral`，最高分约 0.998252，RMS 窗口为 0.18–1.68 秒。该样本适合作为高分错误核听案例，听者可先播放完整原音，再播放切片并对照错误类型。

### 6.2 结果清单

| 文件 | 用途 |
|---|---|
| `cremad_manifest.csv` | 评测输入、演员和真值清单 |
| `predictions_detailed.jsonl` | 逐条模型输出、正确性和核听位置 |
| `metrics_summary.json` | 整体指标和逐类统计，便于程序读取 |
| `metrics_summary.md` | 便于阅读和写报告的简表 |
| `confusion_matrix.csv` | 真实类别到预测类别的原始计数 |
| `confusion_matrix.png` | 同时显示逐行百分比和计数的图片 |
| `class_distribution.png` | 六类真实标签数量 |
| `confidence_distribution.png` | 正确和错误预测的最高分分布 |
| `audit_clips/correct/` | 按最高模型分数排序的正确样本切片 |
| `audit_clips/errors/` | 按最高模型分数排序的错误样本切片 |

---

## 7. 指标定义与实现

### 7.1 基础量

对某一类别，`TP` 是真值属于该类且预测正确的数量，`FP` 是真值不属于该类但预测为该类的数量，`FN` 是真值属于该类但预测到其他类别的数量。`Support` 是该类真值数量。

\[
P=\frac{TP}{TP+FP},\qquad R=\frac{TP}{TP+FN},\qquad F1=\frac{2PR}{P+R}
\]

实现调用 scikit-learn `precision_recall_fscore_support(..., labels=CREMA_LABELS, zero_division=0)`。类别外预测记为错误，仍会增加该样本真实类别的 FN。预测类别数量不足时，脚本以零值处理分母为零的情形。

### 7.2 WAF

WAF 是按六类真值支持数加权平均 F1。设第 `c` 类支持数为 `n_c`，样本总数为 `N`：

\[
\operatorname{WAF}=\sum_{c=1}^{6}\frac{n_c}{N}F1_c
\]

样本较多的类别对结果贡献较大。本次各类支持数接近，故 WAF 与 Macro-F1 相近。

### 7.3 WA

当前 CREMA-D 是单标签分类，WA 等于正确预测条数除以样本总数：

\[
\operatorname{WA}=\frac{6453}{7442}=0.8671056
\]

`out_of_set` 预测在分母中保留且计为错误。

### 7.4 UA 与 Macro-F1

UA 是六个类别的召回率算术平均，Macro-F1 是六个类别 F1 的算术平均：

\[
\operatorname{UA}=\frac{1}{6}\sum_{c=1}^{6}R_c,\qquad
\operatorname{MacroF1}=\frac{1}{6}\sum_{c=1}^{6}F1_c
\]

本次六类均有真实样本。若仅运行少量文件，缺失类别会按脚本现行口径计零，因此小样本运行只用于验证程序。

### 7.5 CREMA-D 与 MER 指标的区别

CREMA-D 主实验是单标签，因此 WA 是整体准确率。前期 MER 实验是多标签，在当前 `src/metrics.py` 中，WA 定义为按真实支持数加权的类别召回，即 micro recall；完整标签集合完全匹配单独记为 `Subset-Accuracy`。MER 多标签的 Macro-F1 只对有真实正样本的类别平均，`Macro-F1-All-Classes` 包含全部类别。两个任务的数值不应不加说明地并列比较。 [多标签指标实现](src/metrics.py)

---

## 8. 混淆矩阵与实验结果

### 8.1 总体指标

| 指标 | 结果 | 解释 |
|---|---:|---|
| 测试样本数 | 7,442 | 解压后的完整 WAV 清单 |
| 正确 | 6,453 | 映射预测与表演标签相同 |
| 错误 | 989 | 包含 10 个 `out_of_set` |
| WAF | 0.8670 | 按支持数加权的六类 F1 |
| WA | 0.8671 | 单标签整体准确率 |
| UA | 0.8700 | 六类召回率等权平均 |
| Macro-F1 | 0.8667 | 六类 F1 等权平均 |

### 8.2 每类指标

| 类别 | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| angry | 0.9025 | 0.9614 | 0.9310 | 1,271 |
| disgusted | 0.9267 | 0.7962 | 0.8565 | 1,271 |
| fearful | 0.9328 | 0.7317 | 0.8201 | 1,271 |
| happy | 0.9460 | 0.9229 | 0.9343 | 1,271 |
| neutral | 0.7537 | 0.9853 | 0.8541 | 1,087 |
| sad | 0.7869 | 0.8222 | 0.8042 | 1,271 |

这些是模型在本份数据上的观测统计。`fearful` 的召回率为 0.7317，表示对应的 1,271 条表演目标为恐惧的音频中，有约 73.17% 被预测为恐惧。`neutral` 的召回率较高，但 Precision 为 0.7537，说明不少其他真值样本也被归为中性。

### 8.3 矩阵读取方式

下表的**行是真实表演标签，列是映射后的预测标签**。每个单元格的数字为原始样本数。`out_of_set` 没有真值样本，因此其行全为零。

| 真值 / 预测 | angry | disgusted | fearful | happy | neutral | sad | out_of_set |
|---|---:|---:|---:|---:|---:|---:|---:|
| angry | 1222 | 14 | 5 | 7 | 20 | 2 | 1 |
| disgusted | 81 | 1012 | 15 | 16 | 64 | 82 | 1 |
| fearful | 23 | 32 | 930 | 28 | 70 | 185 | 3 |
| happy | 21 | 7 | 9 | 1173 | 50 | 7 | 4 |
| neutral | 2 | 0 | 1 | 6 | 1071 | 7 | 0 |
| sad | 5 | 27 | 37 | 10 | 146 | 1045 | 1 |
| out_of_set | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

例如 `fearful → sad` 为 185 条，占真实 `fearful` 的 185 / 1,271 ≈ 14.56%；`sad → neutral` 为 146 条，占真实 `sad` 的约 11.49%。这些计数指出值得进一步核听的错误类型，本身不能证明出错的声学原因。

PNG 按真实类别行归一，每个单元格显示该预测占该行的百分比和 `(n=原始数量)`；CSV 保存原始计数。图采用 300 DPI 导出。

![CREMA-D 混淆矩阵，逐行百分比与样本数](crema_d_ser/report_figures/confusion_matrix.png)

### 8.4 置信度分布

置信度图分别统计预测正确与预测错误样本的最高模型分数。它用于定位高分错例，也能反映输出集中程度。该图是分数直方图，不能单独作为概率校准曲线。

![正确与错误预测的最高分分布](crema_d_ser/report_figures/confidence_distribution.png)

---

## 9. 声学证据与核听

### 9.1 波形和 RMS

数字音频可以表示为离散波形 `x[n]`。某窗口内的均方根振幅为：

\[
\operatorname{RMS}=\sqrt{\frac{1}{L}\sum_{n=0}^{L-1}x[n]^2}
\]

RMS 反映该窗口的信号强弱，结果受说话音量、距离、增益、压缩和背景声影响。`rms_dbfs` 以数字满幅为参照，计算 `20 log10(RMS)`。响度大不自动说明情绪强烈。

### 9.2 1.5 秒窗口搜索

`acoustic_evidence()` 默认将 16 kHz 波形分成候选窗口，窗口长度为 1.5 秒，步长为 0.01 秒，分别计算 RMS，选择 RMS 最大的候选窗口。片段不足 1.5 秒时，窗口覆盖可用音频；当前实现对长于窗口的片段按整步长生成完整窗口。

记录中的 `start_sec`、`end_sec` 是相对整段音频起点的时间。`energy_mass` 是所选窗口 RMS 除以所有**重叠候选窗口** RMS 之和，依赖窗口长度和步长，不能理解为整段音频能量占比、类别贡献度或概率。该窗口用于给核听提供起点，不能当作模型注意力或情绪发生时间的人工标注。

### 9.3 核听片段

指定 `--export-clips --top-n 20` 时，脚本分别按最高模型分数从正确样本与错例中各选最多 20 条，将对应窗口写为 16 kHz、单声道、PCM 16 位 WAV。本次产生 40 条切片。

建议逐例记录原始标签、预测标签、模型分数、窗口时间，以及完整音频和切片各自听到的停顿、音高变化、重音、语速或背景声。高分正确与高分错误样本是筛选出来的案例，不能代表所有样本的分布。

### 9.4 F0、频谱和模型证据

F0 表示有声段基频，可辅助观察音高变化；频谱图显示不同时间、频率上的能量；RMS 描述振幅强弱。它们与模型分类决策的关系需要通过核听、对照或独立标注验证。原 MER 项目中 `scripts/plot_analysis.py` 有波形、频谱、F0、RMS 及注意力相关绘图，当前独立 CREMA-D 评测脚本只自动生成本节列出的 RMS 窗口、核听 WAV 和三类图表。

---

## 10. 在线 Demo 实现

### 10.1 功能

网页支持浏览器麦克风与音频文件上传，展示九类官方模型分数、最高分类、当前输入波形和短时能量曲线。上传模式可播放完整音频，模型分析开头最多一个窗口。麦克风模式使用滚动窗口持续请求。

静音和非语音会显示相应状态并清除上一条类别分数。默认音量门槛为 `-60 dBFS`，VAD 至少需检测到 300 ms 语音。

### 10.2 浏览器采集流程

`web/app.js` 请求 `getUserMedia()` 麦克风权限，`web/capture.js` 作为 `AudioWorkletProcessor` 每次向主线程发送 2,048 个浮点采样。前端在环形缓冲区中维护最近 3 秒波形，默认约每 1 秒发送一个新窗口；如果上一个请求仍在执行，会等待后续窗口。

上传模式使用浏览器 `OfflineAudioContext` 解码并重采样到 16 kHz，多个声道取平均后提交开头最多 3 秒。播放器可播放整段文件。可读取的编码格式取决于浏览器。

### 10.3 后端 API

| 接口 | 功能 |
|---|---|
| `GET /` | 返回网页 |
| `GET /api/model` | 返回类别、设备、窗口和更新间隔 |
| `POST /api/predict?sample_rate=...` | 接收 PCM 波形并返回状态或分类结果 |

预测接口使用 `application/octet-stream` 和小端单声道 float32 PCM。支持采样率 8,000–192,000 Hz，时长为 0.5 秒至配置窗口上限，样本须为有限值且位于 `[-1, 1]`。后端用互斥锁避免多个请求同时调用模型。输入异常可返回 400，类型错误返回 415，请求过大返回 413，模型忙碌返回 429。

### 10.4 静音与语音检测

后端首先将输入重采样到 16 kHz，计算波形标准差作为低电平检查；标准差小于 `10^(silence_dbfs/20)` 返回 `quiet`。通过电平检查后，FSMN VAD 在 CPU 上识别语音区间，累计区间少于 `min_speech_ms` 时返回 `no_speech`。通过两个检查的音频才送入分类模型。

麦克风页面对 `quiet` 和 `no_speech` 清除原有分类结果，保持监听。VAD 在嘈杂环境和极低电平语音下仍可能误检或漏检，演示时可以通过命令行参数调节。

### 10.5 图形与状态

波形图按画布列提取音频最小、最大振幅；短时能量曲线每约 20 ms 计算 RMS 并转换为 dBFS。该曲线由浏览器对输入音频直接计算，和情绪模型的注意力权重无关。页面标识模型状态、音频长度和推理耗时。模型忙时返回状态，麦克风等待后续窗口重试。

### 10.6 离线与在线路径的差异

| 环节 | 离线 CREMA-D 评测 | 网页 Demo |
|---|---|---|
| 音频长度 | 完整 WAV | 麦克风最近 3 秒，文件开头最多 3 秒 |
| VAD 门控 | 无 | 有 |
| 输出类别 | 原始九类，计分时映射到六类和 `out_of_set` | 展示九类原始结果 |
| 图表 | 混淆矩阵、类别分布、置信度分布 | 当前波形和短时 RMS |
| 保存 | JSONL、表格、图片、可选 WAV | 页面交互，服务端代码不保存录音 |

相同文件若超过 3 秒，网页与离线脚本分析的音频范围不同，预测可能不同。

---

## 11. 部署、运行与复现

### 11.1 环境与模型路径

服务器 Conda 环境为 `survey`。在项目根目录执行以下命令可检查实际解释器和主要库：

```bash
cd /share/home/yuan/speach2vec
"$HOME/.conda/envs/survey/bin/python" -c \
  'import sys, torch, funasr, flask; print(sys.executable); print(torch.__version__); print(torch.cuda.is_available())'
```

依赖清单为父项目 `requirements.txt`。独立工程中的依赖文件通过相对路径引用父清单：

```bash
"$HOME/.conda/envs/survey/bin/python" -m pip install -r crema_d_ser/requirements.txt
```

CUDA 是否可用取决于当前运行节点、已分配 GPU 和 PyTorch 环境。登录节点与 Slurm GPU 计算节点应分别检查。

### 11.2 复现完整评测

在获得 GPU 的计算节点，从项目根目录运行：

```bash
cd /share/home/yuan/speach2vec
env PATH="$HOME/.conda/envs/survey/bin:/usr/bin:/bin" \
  "$HOME/.conda/envs/survey/bin/python" crema_d_ser/evaluate.py \
  --data-root data/CREMA-D \
  --output-dir outputs/cremad_eval_fresh \
  --device cuda:0 \
  --model-local-path "$HOME/.cache/modelscope/models/iic--emotion2vec_plus_base/snapshots/master" \
  --export-clips --top-n 20
```

`outputs/cremad_eval_fresh` 应使用新的目录名。快速检查可额外指定 `--limit 20` 并使用独立输出目录。上面的命令是整理后工程的复现方式，当前正式结果来自整理之前的 `scripts/evaluate_cremad.py` 及补跑作业。

### 11.3 网页运行

在允许运行服务的节点启动：

```bash
cd /share/home/yuan/speach2vec
env PATH="$HOME/.conda/envs/survey/bin:/usr/bin:/bin" \
  "$HOME/.conda/envs/survey/bin/python" crema_d_ser/demo.py \
  --device cpu --port 8000 \
  --model-local-path "$HOME/.cache/modelscope/models/iic--emotion2vec_plus_base/snapshots/master"
```

服务监听启动节点的 `127.0.0.1:8000`。如果服务运行在登录节点，可以从个人电脑建立到登录节点的 SSH 本地转发，再在浏览器打开 `http://localhost:8000`。如果服务运行在计算节点，转发目标必须是该计算节点上监听的服务，并依照集群支持的方式建立通道。当前环境曾出现计算节点直接 SSH 权限不足，具体访问方式以集群实际配置为准。

浏览器麦克风需要 `localhost` 或 HTTPS 等安全上下文，并需要用户授权。Flask 内置服务适用于本地演示。

### 11.4 查看交付与结果

```bash
cd /share/home/yuan/speach2vec
cat outputs/cremad_eval/metrics_summary.md
wc -l outputs/cremad_eval/predictions_detailed.jsonl
ls outputs/cremad_eval
find outputs/cremad_eval/audit_clips -type f | wc -l
```

正式记录应分别得到 7,442 条预测和 40 个核听 WAV。绘图文件可以从服务器复制到本机用于报告。

---

## 12. 实验记录、结论和局限

### 12.1 结果形成过程

1. 下载 CREMA-D 归档并验证 ZIP 完整性，确认 7,442 条 WAV 和 91 位演员。
2. 使用旧入口 `scripts/evaluate_cremad.py` 对音频推理并生成结果。作业 89422 完成 7,441 条，旧正则没有匹配 `1040_ITH_SAD_X.wav`。
3. 放宽正则后用作业 89423 断点补跑缺失文件，最终得到 7,442 条唯一预测并重建统计。
4. 整理出 `crema_d_ser/` 工程。根据服务器文件时间和作业日志，现有正式结果早于独立目录整理，未找到独立目录对全部样本再次执行模型推理的记录。此前将已有结果描述为“独立工程全量重新评测”并不准确。

### 12.2 已验证的范围

已检查完整数据数量、逐条预测行数、清单、指标、矩阵和核听 WAV 数量；服务器上的独立工程 Python 文件通过语法编译。旧网页链路曾使用示例 WAV 进行浏览器上传和模拟麦克风验证。独立目录的 `demo.py` 与网页入口应在目标机器上实际启动后，结合麦克风权限再验证体验。

### 12.3 局限

1. **样本重叠未知。** EmoBox 收录 CREMA-D，官方模型 seed 阶段使用过 EmoBox 学术语音，当前缺少足够信息确认具体样本是否参与已用权重的训练。不能把该结果作为严格未见样本泛化结论。
2. **标签是表演目标。** 文件名标签不等于每位听众对语音实际感知到的情绪。
3. **场景有限。** CREMA-D 为英文表演语音，演员和语句集合有限；网页实际使用可能涉及中文、自发语音和不同设备、房间、噪声。
4. **概率校准未完成。** 高分错误存在，最高分并非经过独立校准的正确概率。
5. **证据定位是 RMS。** 选出的窗口可用于核听，未通过人工时间标注验证，也未计算模型归因。
6. **输入处理不同。** 网页采用 VAD 和短窗，离线评测用完整音频；当前结果不能直接代表实时系统各窗口的准确率。
7. **复现缓存需隔离。** 当前断点续跑只依据 `utt_id`，重新实验应使用新输出目录。

### 12.4 面向小组展示的表述

可以将报告中的结果描述为：

> 本项目使用官方 emotion2vec+ base 情绪分类权重，未在本项目中使用 CREMA-D 标签再次训练，在 CREMA-D 7,442 条音频上进行逐条直接推理。按六类表演情绪和类别外错误口径，得到 WA 0.8671、WAF 0.8670、UA 0.8700 和 Macro-F1 0.8667。项目同时提供混淆矩阵、逐条记录、短时能量核听窗口和网页演示。模型开发数据与评测样本可能存在重叠，结果的独立泛化能力仍需额外验证。

---

## 13. 附录：细粒度语音情绪识别研究梳理

以下内容合并自原 `ser_fine_grained_research.md`，围绕细粒度定义、研究脉络、声学特征、基准与指标进行说明。其与 MER-Caption 相关的实现属于前期探索，与上文 CREMA-D 官方分类头实验采用不同任务协议。原文中过时的配置和指标口径已按当前仓库修订。

### 13.1 细粒度在 SER 中的含义

| 粒度 | 研究问题 | 所需标注与输出 | 与本项目的关系 |
| --- | --- | --- | --- |
| 类别和层级 | 能否区分同一情绪家族中的担忧、恐惧、紧张、失望等状态 | 细粒度类别、同义词规则或情绪层级 | MER-Caption 的开放词汇标签属于这类问题；CREMA-D 当前结果是六类固定标签 |
| 多标签与混合情绪 | 一段声音是否同时表现出多个状态 | 每条语音的标签集合；顺序判断还需要时间标注 | MER-Caption 允许一条片段有多个描述标签，CREMA-D 评测是单标签 |
| 连续维度和强度 | 愉悦、激动、支配等维度是否随时间变化 | 片段级或连续人工评分 | 当前 CREMA-D 代码没有学习或评测 valence、arousal、dominance |
| 时间和证据 | 情绪何时出现、转折或结束，哪些语音支持判断 | 类别级时间区间、连续轨迹或人工证据标注 | 当前离线证据窗口是 RMS 定位，网页显示短时能量，不是情绪边界标注 |

如果一段语音前半段犹豫、后半段明显放松，片段级多标签只能回答是否适用两个标签，不能回答先后顺序。要评测真正的时间定位，需要类别级起止时间和一致的标注协议。

### 13.2 研究脉络与代表性方法

| 论文或方向 | 解决的问题和方法 | 对项目的启发 |
|---|---|---|
| GeMAPS / eGeMAPS | 手工特征提取口径不一致。作者依据发声生理关联、既有证据和自动提取可行性定义紧凑特征，并通过 openSMILE 统一实现 | 可作为可解释声学基线，分析音高、响度、音质和谱特征对情绪类别的贡献 [GeMAPS](https://doi.org/10.1109/TAFFC.2015.2457417) |
| Attentive Statistics Pooling | 均值池化让所有帧等权且丢失离散程度。方法学习帧权重，同时计算加权均值和标准差 | 前期 MER 任务头使用该思想。它不属于当前 CREMA-D 官方分类头，也不能把当前 RMS 窗口称为注意力 |
| wav2vec 2.0、HuBERT、WavLM、SUPERB | 下游标注有限，需要比较通用自监督表征的迁移能力 | 可在同一数据划分、头部和指标下比较通用骨干与情绪专用骨干 [wav2vec 2.0](https://arxiv.org/abs/2006.11477) · [HuBERT](https://arxiv.org/abs/2106.07447) · [WavLM](https://arxiv.org/abs/2110.13900) · [SUPERB](https://arxiv.org/abs/2105.01051) |
| emotion2vec | 通用语音表征没有专门针对情绪迁移。emotion2vec 用在线蒸馏并结合片段级、帧级损失，学习多时间尺度的情绪表征 | 当前直接调用 emotion2vec+ 官方分类头，结果不能拆分为某个声学特征的单独因果贡献 [emotion2vec](https://arxiv.org/abs/2312.15185) |
| OV-MER、AffectGPT、MER2025 | 固定少量基础类难以覆盖复杂表达，逐字匹配无法处理近义标签，描述和多模态线索成为研究对象 | MER-Caption 的标签和描述适合研究开放词汇和多模态标注；当前项目仅音频评测不等于完成 MER-FG 或 MER-D [OV-MER](https://arxiv.org/abs/2410.01495) · [AffectGPT](https://arxiv.org/abs/2501.16566) · [MER2025](https://arxiv.org/html/2504.19423) |

这些工作形成四条常见路线：可迁移的自监督表征、开放和细粒度标签、跨说话人及跨语言泛化，以及带时间证据的可解释识别。CREMA-D 的固定六类结果适合作为工程基线，MER-Caption 适合作为开放词汇与多模态标注的研究背景。

### 13.3 声学特征及可视化

声学特征可以是直接从波形提取的测量值，也可以是神经网络学习的表征。F0、RMS、HNR、jitter、shimmer 和 formants 具有声学单位或明确的信号定义；emotion2vec 嵌入用于分类，但单个维度通常没有独立可解释的声学单位。

| 特征 | 表示的内容 | 可视化和解读 |
|---|---|---|
| 波形、短时 RMS | 振幅变化和相对信号强弱 | 画波形和 dBFS 曲线，注意响度也受距离、增益和背景噪声影响 |
| F0 | 有声段声带振动频率，单位 Hz | 画音高轨迹和各类 F0 分布，需要处理无声帧和说话人音域差异 |
| 功率谱、Log-Mel、MFCC | 时间—频率能量和压缩后的谱形 | 画谱图或 Log-Mel，注意背景音乐也会产生能量峰 |
| 停顿、语速、节奏 | 发声片段、停顿比例和时间组织 | VAD 可估计发声区间，可靠词速通常还需要转写或对齐 |
| jitter、shimmer、HNR、formants | 周期稳定性、谐噪比和声道共振 | 适合 eGeMAPS 或传统分类器对照，受噪声和压缩影响 |

原 MER 项目中的 `scripts/plot_analysis.py` 可画波形、短时频谱、RMS、Praat F0 和注意力。当前 `crema_d_ser/evaluate.py` 自动导出的是类别分布图、置信度图、混淆矩阵、RMS 证据字段和 WAV 切片。当前 CREMA-D 结果没有自动生成 F0 或频谱图。

### 13.4 可选 benchmark 和消融

可在后续实验中使用以下对照，但它们不是当前正式结果：

| 对照 | 实验问题 |
|---|---|
| 多数类或标签频率基线 | 模型是否超过简单先验 |
| eGeMAPS + 逻辑回归或线性 SVM | 标准化手工声学特征能达到什么程度 |
| Log-Mel + 小型 CNN 或 CNN-BiLSTM | 目标数据直接学习时频和时间模式的能力 |
| 冻结 wav2vec 2.0、HuBERT、WavLM | 通用预训练表征与情绪专用表征的差异 |
| emotion2vec 固定帧缓存 + 均值池化、均值标准差、注意力统计池化 | 增益来自二阶统计还是帧重加权 |
| 官方 emotion2vec+ 头与数据集适配头 | 预训练分类头和目标语料监督之间的差异 |

比较时必须统一说话人划分、输入时长、标签空间、阈值搜索、指标和评测数据。MER-Caption 多标签任务的 WA、Subset-Accuracy 和 Macro-F1 口径与 CREMA-D 单标签 WA 不同。

### 13.5 指标和图表的阅读方式

单标签 CREMA-D 主要报告 WAF、WA、UA、Macro-F1、逐类 Precision/Recall/F1/Support 和混淆矩阵。多标签 MER 还需要 Micro-F1、Hamming Loss、Subset-Accuracy、词表覆盖率和预测标签数分布。高频类可能主导 WAF，Macro-F1 能补充小类表现，UA 关注召回率均衡。

建议的图表顺序是类别支持度、混淆矩阵、逐类指标、置信度分布、典型正确与错误样本，最后再看波形、RMS、F0、频谱和核听切片。高权重或高能量片段只能作为核听候选，只有遮挡实验、人工时间标注或独立证据评价才能支持因果解释。

### 13.6 可扩展研究问题

- 开放词汇评测可使用 MER-FG 的词形归一、同义词归并和集合匹配，并同时报告粗粒度与细粒度分数。
- 连续情绪维度可使用 CCC 和 MAE，但需要同一时间轴上的人工评分。
- 时间定位可使用逐帧 F1、区间 IoU、区间 AP 或区间 F1，但必须先取得类别级时间标注。
- 证据有效性可比较高能量、低能量和随机等长窗口遮挡后的分类分数变化，再结合双人核听。

原研究文档中关于 MER-Caption+、开放词汇和注意力池化的讨论可以继续作为论文背景，但当前 CREMA-D 交付应以本报告第 1–12 节的实际代码和结果为准。

