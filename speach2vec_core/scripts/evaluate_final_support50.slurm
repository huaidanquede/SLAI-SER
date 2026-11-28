#!/usr/bin/env bash
#SBATCH --job-name=mer-final-eval
#SBATCH --partition=gpu2node
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=0-04:00:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err

set -Eeuo pipefail

PROJECT_DIR="${SLURM_SUBMIT_DIR:-/share/home/yuan/speach2vec}"
CONDA_ENV_PREFIX="${SER_CONDA_ENV_PREFIX:-${HOME}/.conda/envs/survey}"
OUTPUT_DIR="outputs/final_support50_global_seed42"
CHECKPOINT="outputs/vocab_sensitivity_global_seed42/support50/best.pt"

cd "$PROJECT_DIR"
if [[ -e "$OUTPUT_DIR/metrics_summary.json" ]]; then
    echo "Refusing to repeat held-out test evaluation. Existing result: $OUTPUT_DIR/metrics_summary.json" >&2
    exit 3
fi

module purge
module load cuda/12.8
module load anaconda3
CONDA_BASE="$(conda info --base)"
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV_PREFIX"

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export SER_FEATURE_CACHE_DIR="$PROJECT_DIR/outputs/feature_cache"
mkdir -p "$OUTPUT_DIR"

PYTHON_EXEC="$CONDA_ENV_PREFIX/bin/python"
"$PYTHON_EXEC" -u evaluate.py \
    --config configs/mer_caption_support50_global.yaml \
    --checkpoint "$CHECKPOINT" \
    --output-dir "$OUTPUT_DIR" \
    --allow-test

"$PYTHON_EXEC" -u scripts/plot_analysis.py \
    --predictions "$OUTPUT_DIR/predictions_detailed.jsonl" \
    --metrics "$OUTPUT_DIR/metrics_summary.json" \
    --splits "$OUTPUT_DIR/splits.csv" \
    --train-log outputs/vocab_sensitivity_global_seed42/support50/train_log.csv \
    --output-dir "$OUTPUT_DIR/visualizations" \
    --top-cases 3 \
    --acoustic-per-class 20

echo "Final support50 evaluation and visualization completed at $(date)."
