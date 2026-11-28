#!/usr/bin/env bash
#SBATCH --job-name=mer-vocab-check
#SBATCH --partition=gpu2node
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:2
#SBATCH --mem=32G
#SBATCH --time=0-08:00:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err

set -Eeuo pipefail
trap 'code=$?; echo "ERROR: validation comparison failed with exit code ${code}." >&2; exit "$code"' ERR

PROJECT_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
CONDA_ENV_PREFIX="${SER_CONDA_ENV_PREFIX:-${HOME}/.conda/envs/survey}"
OUTPUT_ROOT="${SER_OUTPUT_ROOT:-outputs/vocab_sensitivity_global_seed42}"
cd "$PROJECT_DIR"

module purge
module load cuda/12.8
module load anaconda3
CONDA_BASE="$(conda info --base)"
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV_PREFIX"
PYTHON_EXEC="$CONDA_ENV_PREFIX/bin/python"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export SER_FEATURE_CACHE_DIR="$PROJECT_DIR/outputs/feature_cache"

mkdir -p "$OUTPUT_ROOT/support5" "$OUTPUT_ROOT/support20" "$OUTPUT_ROOT/support50"

echo "Running validation-only vocabulary sensitivity comparison"
echo "Job ID: ${SLURM_JOB_ID:-local}"
echo "Allocated GPUs: ${CUDA_VISIBLE_DEVICES:-not set}"
echo "Started: $(date)"

srun --exclusive --ntasks=1 --cpus-per-task=2 --gres=gpu:1 "$PYTHON_EXEC" -u train.py \
    --config configs/mer_caption_support20_global.yaml --seed 42 \
    --threshold-mode global --max-epochs 25 \
    --output-dir "$OUTPUT_ROOT/support20" \
    > "$OUTPUT_ROOT/support20/train.out" 2> "$OUTPUT_ROOT/support20/train.err" &
SUPPORT20_PID=$!

srun --exclusive --ntasks=1 --cpus-per-task=2 --gres=gpu:1 "$PYTHON_EXEC" -u train.py \
    --config configs/mer_caption_support50_global.yaml --seed 42 \
    --threshold-mode global --max-epochs 25 \
    --output-dir "$OUTPUT_ROOT/support50" \
    > "$OUTPUT_ROOT/support50/train.out" 2> "$OUTPUT_ROOT/support50/train.err" &
SUPPORT50_PID=$!

SUPPORT20_STATUS=0
SUPPORT50_STATUS=0
wait "$SUPPORT20_PID" || SUPPORT20_STATUS=$?
wait "$SUPPORT50_PID" || SUPPORT50_STATUS=$?
if [[ "$SUPPORT20_STATUS" -ne 0 || "$SUPPORT50_STATUS" -ne 0 ]]; then
    echo "ERROR: support-threshold runs failed (${SUPPORT20_STATUS}, ${SUPPORT50_STATUS})." >&2
    exit 4
fi

echo "Running support-5 global-threshold reference on the shared cache"
srun --ntasks=1 --gres=gpu:1 "$PYTHON_EXEC" -u train.py \
    --config configs/mer_caption_support5_global.yaml --seed 42 \
    --threshold-mode global --max-epochs 25 \
    --output-dir "$OUTPUT_ROOT/support5" \
    > "$OUTPUT_ROOT/support5/train.out" 2> "$OUTPUT_ROOT/support5/train.err"

"$PYTHON_EXEC" - "$OUTPUT_ROOT" <<'PY'
import csv
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
summary = {}
for name in ("support5", "support20", "support50"):
    run_dir = root / name
    rows = list(csv.DictReader((run_dir / "train_log.csv").open(encoding="utf-8")))
    if not rows:
        raise SystemExit(f"No validation rows found for {name}.")
    best = max(rows, key=lambda row: float(row["val_waf"]))
    summary[name] = {
        "label_minimum_train_support": int(name.removeprefix("support")),
        "vocabulary_size": len(__import__("torch").load(run_dir / "best.pt", map_location="cpu", weights_only=True)["classes"]),
        "epochs_completed": len(rows),
        "best_epoch": int(best["epoch"]),
        "best_validation_waf": float(best["val_waf"]),
        "validation_ua": float(best["val_ua"]),
        "validation_macro_f1": float(best["val_macro_f1"]),
        "decision_threshold": best["val_threshold"],
    }
(root / "validation_comparison.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
for name, result in summary.items():
    print(f"{name}: classes={result['vocabulary_size']}, best val WAF={result['best_validation_waf']:.5f} at epoch {result['best_epoch']}")
PY

echo "Validation-only vocabulary comparison completed. No test evaluation was run."
echo "Finished: $(date)"
