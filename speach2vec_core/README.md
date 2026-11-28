# MER-Caption emotion2vec SER baseline

该项目使用阿里 FunASR emotion2vec-base 的帧级表示进行 MER-Caption 音频情绪分类。默认训练冻结的预训练骨干，只训练注意力统计池化和分类头。帧特征在首次运行时提取并缓存，避免每个 epoch 重复运行骨干。项目不使用大语言模型。

## 安装

```bash
conda create -n mer-ser python=3.10 -y
conda activate mer-ser
pip install -r requirements.txt
```

系统还需要可执行的 `ffmpeg` 并确保它位于 `PATH` 中。使用 RTX 4090 时，先根据服务器的 NVIDIA 驱动从 PyTorch 官方安装页选择匹配的 CUDA 版 `torch`，再安装其余依赖。

## 数据格式

直接使用 MER2025 下载包里解压后的 WAV，读取时会转为 16 kHz 单声道。默认配置读取 `track2_train_mercaptionplus.csv` 的 `name` 和 `openset`，用 `track2_test.csv` 作测试。两张表中重叠的样本 ID 只用于测试，剩余训练候选的 10% 用于验证。训练词表只取训练划分中最常见的 20 个标签。测试集每条样本均保留，指标按训练词表计算。JSONL 另存参考标签全集，指标汇总列出词表覆盖率。可按 ID 连接 `track3_train_mercaptionplus.csv` 的 `reason` 供核听。

## 数据集下载失败时

如果 Hugging Face 在当前网络不可达，可以先尝试镜像端点：

```bash
export HF_ENDPOINT="https://hf-mirror.com"
hf download MERChallenge/MER2025 --repo-type dataset --local-dir data/MER-Caption
```

该数据集需要访问审批。先用 Hugging Face 账号打开数据集页面，申请访问并接受使用条款，获批后在 Linux 服务器通过 `hf auth login` 登录同一个账号，再运行下载命令。若服务器无法访问官方 Hugging Face，可在获批账号可访问官方站点的联网机器下载，再用 `rsync` 或 `scp` 将整个目录传到服务器。镜像不能代替数据集访问审批。

## 音频抽取

```bash
python scripts/extract_audio.py \
  --video-dir data/MER-Caption/videos \
  --audio-dir data/MER-Caption/audio \
  --report outputs/audio_extract_report.csv
```

CSV 中的 `utt_id` 默认对应 `audio_dir/utt_id.wav`。也可以在 YAML 的 `data.audio_column` 中提供每条样本的音频路径。

## 训练与评测

```bash
python train.py --config configs/mer_caption_base.yaml
python evaluate.py --config configs/mer_caption_base.yaml --export-clips
python scripts/plot_analysis.py --top-cases 3
```

### Slurm 集群提交

`scripts/train_mer_ser.slurm` 会沿用示例集群的 `gpu2node` 分区、1 张 GPU、4 CPU、32 GB 内存和 `cuda/12.8`，加载 `anaconda3` 并直接激活 `$HOME/.conda/envs/survey`。脚本随后显式调用该环境下的 `bin/python`。训练及其依赖必须安装在这个环境中。它只顺序执行训练、测试评测和可视化，不会启动网页 Demo。最长运行时间请求为 12 小时。请从项目根目录提交，并确认集群允许该时长：

```bash
cd /path/to/speach2vec
sbatch scripts/train_mer_ser.slurm
squeue -u "$USER"
```

脚本会从 YAML 读取输出目录、checkpoint 名和训练日志名。若环境目录不在默认位置，可用 `SER_CONDA_ENV_PREFIX` 覆盖 Conda 环境 prefix；也可用 `SER_CHECKPOINT` 指定 checkpoint 路径，用 `SER_CONFIG` 覆盖 YAML 路径。使用 `SER_EXPORT_CLIPS=1 sbatch scripts/train_mer_ser.slurm` 可额外导出核听切片。Slurm 日志写到提交目录下的 `slurm-mer-ser-JOBID.out` 和 `.err`。网页 Demo 会等训练完成后再单独启动。

`train.py` 会生成划分清单 `outputs/splits.csv`、帧级特征缓存、训练日志和按验证 WAF 保存的 checkpoint。`evaluate.py` 会在测试集导出指标、混淆矩阵、逐条预测、帧权重和可选的核听 WAV。多标签模式的混淆矩阵为每类一个二分类矩阵。

## 评测可视化

图表保存为 PNG，位于 `outputs/visualizations/`。训练曲线显示 loss 和 WAF。类别分布图显示各划分的标注数量。逐类评分图显示测试集的 Precision、Recall 和 F1。置信度图显示正确与错误决策的置信度分布及校准曲线，PR 曲线按类显示。声学分布图用固定种子抽取每类最多 30 条测试音频，绘制 RMS 和有声帧 F0 中位数的箱线图，可用 `--acoustic-per-class` 调整数量。

`--top-cases 3` 从预测正确和错误的样本中各选最多三条高置信度样本。`--utt-id YOUR_UTT_ID` 可指定核听样本。单条样本图使用同一时间轴显示波形、短时谱、RMS、Praat F0 和注意力，并标记最高权重窗口。注意力窗口提供核听线索。绘图脚本需要能访问预测文件中记录的 WAV 和权重文件。

默认使用 Top-K 多标签和 BCE loss。多标签判定阈值由验证集 WAF 选择，保存在 checkpoint 中供测试和 Demo 使用。若另有六类单标签标注，可修改 CSV 路径、列名和 `labels.mode` 切换单标签。预训练骨干走 FunASR 的推理抽取接口，训练更新池化层和分类头。若首次运行不能下载模型，可将 `model.local_path` 改为已下载的 emotion2vec 模型目录。

评测结果位于 `outputs/`，包含 `metrics_summary.json`、Markdown 汇总、300 DPI 混淆矩阵 PNG、原始计数 CSV、逐条 `predictions_detailed.jsonl`、attention 权重和可选的 `audit_clips/`。

## 麦克风网页演示

在 **GPU 计算节点**使用训练环境启动服务。默认读取 `outputs/best.pt`，并按 checkpoint 中的模型配置恢复 emotion2vec、池化层、分类头和类别顺序。若权重已搬到新的目录，用 `--model-local-path /path/to/emotion2vec_base` 指向本地模型文件夹。网页推理只需 checkpoint 和骨干权重。

```bash
python -m pip install -r requirements.txt
python demo.py --config configs/mer_caption_base.yaml --checkpoint outputs/best.pt --port 8000
```

在自己的电脑上开 SSH 转发。将 `GPU_NODE` 换成运行服务的计算节点名，且把账号替换成你的登录账号。如果计算节点可以直接 SSH，省略 `-J yuan@login01`。

```bash
ssh -N -L 8000:127.0.0.1:8000 -J yuan@login01 yuan@GPU_NODE
```

在本机浏览器打开 [http://localhost:8000](http://localhost:8000)，点击「开始识别」并授权麦克风。服务仅监听计算节点的回环地址。本机浏览器使用 HTTPS 或 localhost 获取麦克风权限。默认用 3 秒滚动窗口、约每秒更新一次，实际间隔受推理耗时影响。页面显示模型概率、语音波形、注意力曲线与证据窗口。低于音量门槛时暂停分类。`demo` 配置段可修改窗口、更新间隔和音量门槛。麦克风片段通过 SSH 转发给服务推理，Demo 不保存录音。
