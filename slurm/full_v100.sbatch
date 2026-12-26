#!/bin/bash
#SBATCH --job-name=full_v100
#SBATCH --partition=rocky
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:v100:4
#SBATCH --time=20-00:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=experiments/EXP-003_training_ls/full/v100/logs/%x_%j.out
#SBATCH --error=experiments/EXP-003_training_ls/full/v100/logs/%x_%j.err
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from repository root}"
module load python/miniconda
conda activate "${NEMO_ENV:?Set NEMO_ENV to the environment path}"
export CODEC_WORKSPACE="${CODEC_WORKSPACE:?Set CODEC_WORKSPACE}"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
echo "FULL v100 job=$SLURM_JOB_ID restart=${SLURM_RESTART_COUNT:-0} $(date)"
for retry in 0 1 2; do
    export NUMERICAL_RETRY="$retry"

    run="${SLURM_JOB_ID}_r${SLURM_RESTART_COUNT:-0}"

    if (( retry > 0 )); then
        run="${run}_n${retry}"
    fi

    marker="experiments/EXP-003_training_ls/full/v100/results/$run/NONFINITE.json"

    if srun --kill-on-bad-exit=1 python -u scripts/train_full.py v100; then
        exit 0
    else
        rc=$?
    fi

    if [[ ! -f "$marker" ]] || (( retry == 2 )); then
        exit "$rc"
    fi

    echo "Numerical failure detected. Resuming from checkpoint."
    sleep 30
done
