#!/bin/bash
#SBATCH --job-name=lsi_s2_trufm_frozen
#SBATCH --partition=gpu_h200
#SBATCH --gres=gpu:3g.71gb:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=/home/gpu_worker7/working/TRU-FM/slurm/ritmo_s2_frozen_%j.log

set -euo pipefail
cd /home/gpu_worker7/working/TRU-FM
mkdir -p experiments/ritmo_s2_4ch_frozen
/home/gpu_worker7/miniconda3/envs/fm2/bin/python \
  scripts/finetune/finetune_ritmo_stage2.py \
  --cohort-dir data/processed/ritmo_inh_stage2_4ch_eval_v01 \
  --output-dir experiments/ritmo_s2_4ch_frozen \
  --epochs 12 \
  --batch-size 24 \
  --num-workers 8 \
  --min-train-positives 10
