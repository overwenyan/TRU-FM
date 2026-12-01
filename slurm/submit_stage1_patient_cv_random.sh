#!/bin/bash
#SBATCH --job-name=lsi@cv@random
#SBATCH --partition=gpu_h200
#SBATCH --gres=gpu:3g.71gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=2-00:00:00
#SBATCH --array=0-29%2
set -euxo pipefail
export PYTHONPATH=.:src
export LD_LIBRARY_PATH=/home/gpu_worker7/miniconda3/envs/fm2/lib
export OMP_NUM_THREADS=4
task=$SLURM_ARRAY_TASK_ID
protocol=occurrence
if (( task >= 15 )); then
    protocol=timing
fi
fold=$((task / 3 % 5))
seed=$((task % 3))
exec /home/gpu_worker7/miniconda3/envs/fm2/bin/python -u scripts/stage1_patient_cv_neural.py \
    data/processed/ritmo_stage1_patient_cv_2026-12-01 \
    "experiments/stage1_followup2_2026-12-01/${protocol}_random_s${seed}/fold${fold}" \
    "$protocol" random "$fold" "$seed"
