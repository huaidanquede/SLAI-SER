#!/usr/bin/env bash
#SBATCH --job-name=mer-ser
#SBATCH --partition=gpu2node
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:2
#SBATCH --mem=32G
#SBATCH --time=0-12:00:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err

set -Eeuo pipefail

on_error() {
    local exit_code=$?
    echo "ERROR: Slurm job failed with exit code ${exit_code} at line ${BASH_LINENO[0]:-unknown}." >&2
    echo "Check the Slurm output and error files for details." >&2
    exit "$exit_code"
}
trap on_error ERR

PROJECT_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
CONFIG_PATH="${SER_CONFIG:-configs/mer_caption_base.yaml}"
CONDA_ENV_PREFIX="${SER_CONDA_ENV_PREFIX:-${HOME}/.conda/envs/survey}"

cd "$PROJECT_DIR"

if [[ ! -f "$CONFIG_PATH" ]]; then
    echo "ERROR: Config file not found: $PROJECT_DIR/$CONFIG_PATH" >&2
    exit 2
fi

echo "========================================================"
echo "MER-Caption emotion2vec training and evaluation job"
echo "Job ID: ${SLURM_JOB_ID:-local}"
echo "Node: $(hostname)"
echo "Project: $PROJECT_DIR"
echo "Config: $CONFIG_PATH"
echo "Allocated GPUs: ${CUDA_VISIBLE_DEVICES:-not set}"
echo "Started: $(date)"
echo "========================================================"

module purge
module load cuda/12.8
module load anaconda3

CONDA_BASE="$(conda info --base)"
source "$CONDA_BASE/etc/profile.d/conda.sh"
if [[ ! -x "$CONDA_ENV_PREFIX/bin/python" ]]; then
    echo "ERROR: Conda environment Python was not found at $CONDA_ENV_PREFIX/bin/python" >&2
    echo "Set SER_CONDA_ENV_PREFIX to the environment prefix if it is stored elsewhere." >&2
    exit 2
fi
conda activate "$CONDA_ENV_PREFIX"

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

PYTHON_EXEC="$CONDA_ENV_PREFIX/bin/python"
OUTPUT_ROOT="${SER_OUTPUT_ROOT:-outputs/full_train_support5_seed42}"
RUN_SEED="${SER_SEED:-42}"

if [[ ! -x "$PYTHON_EXEC" ]]; then
    echo "ERROR: Python interpreter is not executable: $PYTHON_EXEC" >&2
    exit 2
fi

echo "Python: $PYTHON_EXEC"
"$PYTHON_EXEC" --version

"$PYTHON_EXEC" - <<'PY'
import torch

print(f"PyTorch: {torch.__version__}")
print(f"PyTorch CUDA: {torch.version.cuda}")
if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable inside this Slurm job. Check the loaded modules and PyTorch build.")
print(f"GPU: {torch.cuda.get_device_name(0)}")
PY

mapfile -t OUTPUT_SETTINGS < <("$PYTHON_EXEC" - "$CONFIG_PATH" <<'PY'
import sys
import yaml

with open(sys.argv[1], encoding="utf-8") as config_file:
    config = yaml.safe_load(config_file)

print(config["train"].get("checkpoint_name", "best.pt"))
print(config["train"].get("log_name", "train_log.csv"))
PY
)

if [[ "${#OUTPUT_SETTINGS[@]}" -ne 2 ]]; then
    echo "ERROR: Could not read train output paths from $CONFIG_PATH." >&2
    exit 2
fi

CHECKPOINT_NAME="${OUTPUT_SETTINGS[0]}"
TRAIN_LOG_NAME="${OUTPUT_SETTINGS[1]}"
SHARED_CACHE="$PROJECT_DIR/outputs/feature_cache"
mkdir -p "$OUTPUT_ROOT"
export SER_FEATURE_CACHE_DIR="$SHARED_CACHE"

echo "--------------------------------------------------------"
echo "Training emotion2vec attentive pooling and classifier"
RUN_DIR="$OUTPUT_ROOT/run"
MODERATE_DIR="$OUTPUT_ROOT/candidate_moderate"
STRONG_DIR="$OUTPUT_ROOT/candidate_strong"
mkdir -p "$RUN_DIR" "$MODERATE_DIR" "$STRONG_DIR"

echo "Preparing the train/validation frame cache across both allocated GPUs"
srun --exclusive --ntasks=1 --cpus-per-task=2 --gres=gpu:1 "$PYTHON_EXEC" -u train.py \
    --config "$CONFIG_PATH" --seed "$RUN_SEED" --output-dir "$RUN_DIR" --cache-only \
    --cache-shard-index 0 --cache-num-shards 2 \
    > "$RUN_DIR/cache_shard_0.out" 2> "$RUN_DIR/cache_shard_0.err" &
CACHE_FIRST_PID=$!
srun --exclusive --ntasks=1 --cpus-per-task=2 --gres=gpu:1 "$PYTHON_EXEC" -u train.py \
    --config "$CONFIG_PATH" --seed "$RUN_SEED" --output-dir "$RUN_DIR" --cache-only \
    --cache-shard-index 1 --cache-num-shards 2 \
    > "$RUN_DIR/cache_shard_1.out" 2> "$RUN_DIR/cache_shard_1.err" &
CACHE_SECOND_PID=$!
CACHE_FIRST_STATUS=0
CACHE_SECOND_STATUS=0
wait "$CACHE_FIRST_PID" || CACHE_FIRST_STATUS=$?
wait "$CACHE_SECOND_PID" || CACHE_SECOND_STATUS=$?
if [[ "$CACHE_FIRST_STATUS" -ne 0 || "$CACHE_SECOND_STATUS" -ne 0 ]]; then
    echo "ERROR: Feature-cache shards failed with statuses ${CACHE_FIRST_STATUS} and ${CACHE_SECOND_STATUS}." >&2
    exit 4
fi

echo "Training two regularization candidates on separate GPUs"
srun --exclusive --ntasks=1 --gres=gpu:1 "$PYTHON_EXEC" -u train.py --config "$CONFIG_PATH" --seed "$RUN_SEED" --dropout 0.4 --weight-decay 0.0005 --output-dir "$MODERATE_DIR" > "$MODERATE_DIR/slurm.out" 2> "$MODERATE_DIR/slurm.err" &
FIRST_STEP_PID=$!
srun --exclusive --ntasks=1 --gres=gpu:1 "$PYTHON_EXEC" -u train.py --config "$CONFIG_PATH" --seed "$((RUN_SEED + 1))" --dropout 0.6 --weight-decay 0.002 --output-dir "$STRONG_DIR" > "$STRONG_DIR/slurm.out" 2> "$STRONG_DIR/slurm.err" &
SECOND_STEP_PID=$!
FIRST_STATUS=0
SECOND_STATUS=0
wait "$FIRST_STEP_PID" || FIRST_STATUS=$?
wait "$SECOND_STEP_PID" || SECOND_STATUS=$?
if [[ "$FIRST_STATUS" -ne 0 || "$SECOND_STATUS" -ne 0 ]]; then
    echo "ERROR: Candidate training steps failed with statuses ${FIRST_STATUS} and ${SECOND_STATUS}." >&2
    exit 4
fi

echo "--------------------------------------------------------"
echo "Selecting a checkpoint using validation WAF only"
"$PYTHON_EXEC" - "$OUTPUT_ROOT" "$CHECKPOINT_NAME" <<'PY'
import csv
import json
import shutil
import sys
from pathlib import Path

root = Path(sys.argv[1])
checkpoint_name = sys.argv[2]
candidates = []
for run_dir in sorted(root.glob("candidate_*")):
    log_path = run_dir / "train_log.csv"
    checkpoint_path = run_dir / checkpoint_name
    if not log_path.is_file() or not checkpoint_path.is_file():
        continue
    rows = list(csv.DictReader(log_path.open(encoding="utf-8")))
    if rows:
        best_row = max(rows, key=lambda row: float(row["val_waf"]))
        candidates.append((float(best_row["val_waf"]), int(best_row["epoch"]), run_dir, checkpoint_path))
if not candidates:
    raise SystemExit("No complete candidate checkpoints were produced.")
score, epoch, run_dir, checkpoint_path = max(candidates, key=lambda item: (item[0], -item[1], item[2].name))
selected_dir = root / "selected"
selected_dir.mkdir(parents=True, exist_ok=True)
shutil.copy2(checkpoint_path, selected_dir / checkpoint_name)
shutil.copy2(run_dir / "train_log.csv", selected_dir / "train_log.csv")
shutil.copy2(run_dir / "splits.csv", selected_dir / "splits.csv")
(selected_dir / "selection.json").write_text(json.dumps({
    "selected_run": run_dir.name,
    "best_epoch": epoch,
    "validation_waf": score,
    "selection_criterion": "validation WAF",
}, indent=2), encoding="utf-8")
print(f"Selected {run_dir.name}, epoch={epoch}, validation WAF={score:.4f}")
PY

CHECKPOINT_PATH="$OUTPUT_ROOT/selected/$CHECKPOINT_NAME"
VISUALIZATION_DIR="$OUTPUT_ROOT/selected/visualizations"

echo "--------------------------------------------------------"
echo "Evaluating held-out test split"
if [[ "${SER_EXPORT_CLIPS:-0}" == "1" ]]; then
srun --ntasks=1 "$PYTHON_EXEC" -u evaluate.py --config "$CONFIG_PATH" --output-dir "$OUTPUT_ROOT/selected" --checkpoint "$CHECKPOINT_PATH" --export-clips
else
    srun --ntasks=1 "$PYTHON_EXEC" -u evaluate.py --config "$CONFIG_PATH" --output-dir "$OUTPUT_ROOT/selected" --checkpoint "$CHECKPOINT_PATH"
fi

echo "--------------------------------------------------------"
echo "Exporting training, test, and acoustic visualizations"
srun --ntasks=1 "$PYTHON_EXEC" -u scripts/plot_analysis.py \
    --train-log "$OUTPUT_ROOT/selected/$TRAIN_LOG_NAME" \
    --metrics "$OUTPUT_ROOT/selected/metrics_summary.json" \
    --splits "$OUTPUT_ROOT/selected/splits.csv" \
    --predictions "$OUTPUT_ROOT/selected/predictions_detailed.jsonl" \
    --output-dir "$VISUALIZATION_DIR" \
    --top-cases 3 \
    --acoustic-per-class 30

echo "========================================================"
echo "MER-Caption emotion2vec training, evaluation, and visualizations completed successfully."
echo "Checkpoint: $CHECKPOINT_PATH"
echo "Evaluation artifacts: $PROJECT_DIR/$OUTPUT_ROOT/selected"
echo "Finished: $(date)"
echo "========================================================"
