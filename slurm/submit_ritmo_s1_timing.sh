#!/bin/bash
#SBATCH --job-name=RLSI_S1_TIMING
#SBATCH --partition=gpu_h200
#SBATCH --gres=gpu:3g.71gb:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=/home/gpu_worker7/working/TRU-FM/slurm/ritmo_s1_timing_%j.log

set -euo pipefail
cd /home/gpu_worker7/working/TRU-FM

mkdir -p experiments/ritmo_s1_early15_timing_frozen
/home/gpu_worker7/miniconda3/envs/fm2/bin/python -u \
  scripts/finetune/finetune_ritmo_lsi_group_timing.py \
  --cohort-dir data/processed/ritmo_inh_stage1_early15_timing_v01 \
  --cache-dir data/processed/ritmo_inh_stage1_4ch_imputed_v01/waveform_cache \
  --output-dir experiments/ritmo_s1_early15_timing_frozen \
  --epochs 15 --batch-size 8 --num-workers 2 --device cuda \
  --min-train-positives 10
