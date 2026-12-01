#!/bin/bash
#SBATCH --job-name=lsi@cv@late
#SBATCH --partition=gpu_h200
#SBATCH --gres=gpu:3g.71gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --array=0-1%1
set -euxo pipefail
export PYTHONPATH=.:src:experiments/stage1_followup_2026-12-01/deps
export LD_LIBRARY_PATH=/home/gpu_worker7/miniconda3/envs/fm2/lib
export OMP_NUM_THREADS=4
protocols=(occurrence timing)
protocol=${protocols[SLURM_ARRAY_TASK_ID]}
python=/home/gpu_worker7/miniconda3/envs/fm2/bin/python
cohort=data/processed/ritmo_stage1_patient_cv_2026-12-01
out=experiments/stage1_followup2_2026-12-01
backbone=$("$python" scripts/select_stage1_initialization.py "$protocol")
"$python" -u scripts/stage1_patient_cv_embeddings.py "$cohort" "$backbone" "$out/embeddings_$protocol"
exec "$python" -u scripts/stage1_patient_cv_gbt.py "$cohort" "$out/late_$protocol" \
    --protocol "$protocol" --embeddings "$out/embeddings_$protocol/embeddings.npz"
