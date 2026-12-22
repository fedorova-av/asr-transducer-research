#!/bin/bash
#SBATCH --job-name=full_a100
#SBATCH --partition=gpu-ef-quick
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:a100:2
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=experiments/EXP-003_training_ls/full/a100/logs/%x_%j.out
#SBATCH --error=experiments/EXP-003_training_ls/full/a100/logs/%x_%j.err
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from repository root}"
module load python/miniconda
conda activate "${NEMO_ENV:?Set NEMO_ENV to the environment path}"
export CODEC_WORKSPACE="${CODEC_WORKSPACE:?Set CODEC_WORKSPACE}"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
echo "FULL a100 job=$SLURM_JOB_ID restart=${SLURM_RESTART_COUNT:-0} $(date)"
srun --kill-on-bad-exit=1 python -u scripts/train_full.py a100
