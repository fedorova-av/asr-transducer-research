#!/bin/bash

#SBATCH --job-name=exp002_fc_ls
#SBATCH --partition=rocky
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gpus=1
#SBATCH --time=06:00:00
#SBATCH --output=experiments/EXP-002_baseline_ls/logs/%x_%j.out
#SBATCH --error=experiments/EXP-002_baseline_ls/logs/%x_%j.err

set -eo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit from repository root}"

module load python/miniconda
conda activate "${NEMO_ENV:?Set NEMO_ENV to the environment path}"

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false

echo "========================================"
echo "EXP-002 | FastConformer RNN-T"
echo "Paper Table 4 | LibriSpeech test-other"
echo "========================================"

echo "Job ID: $SLURM_JOB_ID"
echo "Hostname: $(hostname)"
echo "Start: $(date)"
echo "Python: $(which python)"
echo "Working directory: $(pwd)"

echo "========================================"
echo "GPU INFORMATION"
echo "========================================"

nvidia-smi

echo "========================================"
echo "RUNNING EVALUATION"
echo "========================================"

python -u scripts/evaluate_asr_ls.py

echo "========================================"
echo "Finish: $(date)"
echo "EXPERIMENT FINISHED"
echo "========================================"
