#!/usr/bin/env bash
# TRU-FM v01 self-supervised pretraining: Mamba1 multi-channel masked
# reconstruction.  RITMO cases were removed before sampling; this job sees
# only data/processed/tru_s1024_k120_fh60_m20_v01/parquet.
#
# Submit from the TRU-FM repository.  The pretraining implementation is
# intentionally vendored under TRU-FM so this project is independently
# reproducible from the CSICU-FM project:
#   sbatch /home/gpu_worker7/working/TRU-FM/jobs/pretrain_trufm_v01_mamba1mc_large.sh
#
#SBATCH --job-name=trufm_v01_m1mc_large
#SBATCH --partition=gpu_h200
#SBATCH --gres=gpu:3g.71gb:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=7-00:00:00
#SBATCH --output=/home/gpu_worker7/working/TRU-FM/logs/slurm/%j_trufm_v01_m1mc_large.out
#SBATCH --error=/home/gpu_worker7/working/TRU-FM/logs/slurm/%j_trufm_v01_m1mc_large.err

set -euo pipefail

TRU_PROJECT=/home/gpu_worker7/working/TRU-FM
PYTHON=/home/gpu_worker7/miniconda3/envs/fm2/bin/python
export LD_LIBRARY_PATH=/home/gpu_worker7/miniconda3/envs/fm2/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
DATA_DIR="$TRU_PROJECT/data/processed/tru_s1024_k120_fh60_m20_v01/parquet"
OUTPUT_DIR="$TRU_PROJECT/experiments/pretrain"

mkdir -p "$TRU_PROJECT/logs/slurm" "$OUTPUT_DIR"
cd "$TRU_PROJECT"

# lambda-scalar exposes logical Slurm GRES slices that are not always valid
# CUDA indices inside this environment.  The existing H200 pretraining jobs
# use physical GPU 0 explicitly.
SLURM_ASSIGNED_CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}
export CUDA_VISIBLE_DEVICES=0

echo "START $(date --iso-8601=seconds) | job=${SLURM_JOB_ID:-local} | host=$(hostname)"
echo "Slurm GRES index=$SLURM_ASSIGNED_CUDA_VISIBLE_DEVICES | physical CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
echo "TRU data: $DATA_DIR"
echo "Model: Mamba1-MC-large | ECG2+PPG MAE reconstruction | 1024 samples | patch=8"
echo "Split: deterministic case_hash-disjoint 90/10 | data seed=42"
echo "Sampling provenance: TRU v01, K=120 sec, first-hour target=60%, max=20/case"
echo "RITMO: excluded upstream by trufilelist_exclude_ritmo_pretraining.csv"
"$PYTHON" -c "from mamba_ssm import Mamba; print('mamba-ssm fast backend: OK')"

"$PYTHON" -u scripts/pretrain/pretrain_mamba1_multichannel.py \
  --data_dir "$DATA_DIR" \
  --model_type mamba1 \
  --size large \
  --patch_size 8 \
  --window_size 1024 \
  --batch_size 32 \
  --accum_steps 4 \
  --lr 1e-4 \
  --num_workers 0 \
  --cache_signals \
  --floating_mask \
  --mask_min 0.10 \
  --mask_max 0.25 \
  --loss_type mse \
  --max_epochs 50 \
  --early_stop \
  --patience 10 \
  --include_channels "ECG2w,PPGw" \
  --min_channels 2 \
  --data_seed 42 \
  --process_title "Mamba1MC-l_b32x4_p8@TRU" \
  --device 0 \
  --output_dir "$OUTPUT_DIR"

echo "COMPLETE $(date --iso-8601=seconds)"
