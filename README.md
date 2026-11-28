# SLAI-SER：细粒度语音情绪识别与声学证据分析

本项目围绕 CREMA-D 语音，比较模型对六类情绪的判断及其声学证据描述。项目包含开源权重模型的本地评测，以及两套分别开发的闭源模型 API 方案。

## 模型方案与代码目录

### 开源 / 开放权重模型：本地推理

- **Qwen2.5-Omni-7B**
- **MiniCPM-o 2.6**

两款模型的本地推理入口分别是 `scripts/run_qwen_omni.py` 和 `scripts/run_minicpm_o.py`，共同使用 `scripts/prompts.py` 中的提示词和输出解析逻辑。评测代码不调用闭源模型 API。

### 闭源模型：API 调用

以下两个目录属于闭源 API 调用方案，**由不同开发线分别实现和维护**，不是同一个方案拆分出来的子目录：

- `speach2vec_core/`：独立开发的闭源 API 调用方案。
- `cremad_eval_results/`：另一套独立开发的闭源 API 调用及 CREMA-D 评测结果。

根目录下的开源权重评测脚本与以上两个闭源 API 方案相互区分。`speach2vec_core/` 内还保留有独立的 emotion2vec 本地基线代码和对应文档；它不属于根目录的 Qwen / MiniCPM 评测流程。

## 项目结构

```text
.
├── README.md                         # 项目说明、方案划分与目录结构
├── 任务书.md                         # 评测任务要求、统一提示词和交付规范
├── 开源模型设计.md                   # 开源模型评测及分析方案
├── opensource_evaluation.ipynb        # 开源模型评测与分析 Notebook
├── scripts/                           # 开源权重模型推理、评测、分析和绘图脚本
├── data/
│   └── cremad_eval_120_balanced/      # 120 条均衡子集的清单、标签和准备脚本
├── results/                           # 开源模型基线预测、指标、图表与报告
├── results_v2/                        # 开源模型第二版实验及对比结果
├── tools/                             # 人工核听评分与多模型对比前端工作台
├── speach2vec_core/                   # 独立开发的闭源 API 方案工作区
└── cremad_eval_results/               # 独立开发的闭源 API 评测结果与分析文件
```

### 主要目录说明

| 路径 | 用途 |
|---|---|
| `scripts/` | 开源权重模型本地推理及评测分析。`run_qwen_omni.py`、`run_minicpm_o.py` 分别运行两款开源模型；其他脚本用于汇总预测、证据审计和绘图。 |
| `data/cremad_eval_120_balanced/` | 均衡评测子集的匿名推理清单、参考标签、同句异情绪分组、证据抽查清单及数据准备脚本。音频文件不纳入 Git。 |
| `results/` | 开源模型基线预测、评测表格、可视化和报告。 |
| `results_v2/` | 开源模型第二版实验结果及与基线的对照分析。 |
| `tools/` | 零依赖本地 Web 工作台（`audit_server.py` + `static/`），用于依据《任务书.md》对模型预测与声学证据进行人工核听评分和导出汇总。 |
| `speach2vec_core/` | 单独开发的闭源 API 方案目录；其中同时保留 emotion2vec 本地基线实现及其项目文档。 |
| `cremad_eval_results/` | 单独开发的另一套闭源 API 评测方案的预测、指标和分析结果。 |

## 人工核听评分前端（`tools/`）

本项目在 [`tools/`](tools/README.md) 提供了零第三方依赖（仅需 Python 3 标准库）的本地 Web 工作台，严格依据 [`任务书.md`](任务书.md) §6.3 和 §6.4 辅助完成音频核听与声学证据评分。

### 1. 启动服务

```bash
python3 tools/audit_server.py
```

启动后在浏览器访问终端打印的地址（默认 `http://127.0.0.1:8765`）。若在远程服务器运行并通过 SSH 端口转发或局域网访问，可指定监听地址和端口：

```bash
python3 tools/audit_server.py --host 0.0.0.0 --port 8765 --run results
```

### 2. 使用流程

1. **选择评测目录与样本范围**：左上角可在 `results`、`results_v2` 等目录间切换；顶部范围栏默认选中 `24条声学核听集 (§6.4)`，也可切换到 `全部 120 条`、`同句异情绪 3 组 (§6.3)`、`分歧 / 无效输出样本` 或 `已标典型案例`。
2. **开启盲听模式（推荐）**：点击右上角 `盲听模式`（或按 `R`）隐藏真实情绪、强度与原文件名，避免先入为主。
3. **听音与记录听感**：点击波形图任意位置可跳转播放，支持 `0.75x / 1.0x / 1.25x` 倍速与循环；可勾选实际听到的声学线索（音高、响度、语速、停顿、颤抖、气声等）、填写盲听情绪判断，或勾选“标记为 §6.3 典型错误/分歧案例”。下方提供 `acoustic_features_120.csv` 客观指标作参考（当 `F0=0Hz` 或浊音比过低时会自动显示预警提示）。
4. **对模型证据打分（0 / 1 / 2）**：在下方各模型卡片中，对比模型输出的 `evidence` 给出 **0 分（不符）/ 1 分（笼统）/ 2 分（具体且吻合）**，可附加诊断标签与评分依据，也可展开 `raw_output` 查看原始返回 JSON。
5. **自动保存与统计汇总**：所有评分会自动实时写入 `<run>/human_audit/`（包含 `human_audit_scores.json`、`human_audit_scored.csv`、`human_audit_summary.csv`）；切换到顶部 `统计汇总与任务书指标` 标签页即可查看实时均分、“判对但证据 ≤1 分”比例、分类/强度指标汇总，或通过右上角 `导出 CSV / 导出 JSON` 下载结果。

### 3. 常用快捷键

- `Space`：播放 / 暂停音频
- `A`：从头重播当前音频
- `←` / `→`：切换上一条 / 下一条样本
- `R`：切换盲听模式（显示/隐藏真实标签）

## 数据与运行说明

评测数据的组织方式和使用约束见 [`data/cremad_eval_120_balanced/README.md`](data/cremad_eval_120_balanced/README.md)。此前已纳入版本控制的 `data/cremad_eval_120_balanced.zip` 和 `cremad_eval_results/cremad_eval/audit_clips/` 音频保持跟踪；本次不新增未跟踪的评测音频文件。

开源模型评测依赖对应模型权重和 GPU 环境。请先根据本机环境安装 PyTorch、Transformers 及模型所需依赖，再运行相应脚本。模型权重路径可通过 `--model-path` 指定，数据和结果目录可通过 `--data-dir`、`--output-dir` 指定。

闭源 API 方案的配置、运行方法和依赖以各自目录内的文档为准。不要将 API 密钥或其他凭据提交到仓库。
