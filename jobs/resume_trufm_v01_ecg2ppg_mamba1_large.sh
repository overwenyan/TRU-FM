#!/usr/bin/env bash
# Resume TRU-FM v01 from the completed epoch-15 checkpoint, specializing the
# continuing reconstruction objective to paired ECG2w+PPGw windows.
#
# No explicit Slurm wall time is requested: gpu_h200 has DefaultTime=NONE and
# MaxTime=UNLIMITED. The training process is pinned to physical CUDA device 0.
#SBATCH --job-name=trufm_v01_e2p_resume
#SBATCH --partition=gpu_h200
#SBATCH --gres=gpu:3g.71gb:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --output=/home/gpu_worker7/working/TRU-FM/logs/slurm/%j_trufm_v01_e2p_resume.out
#SBATCH --error=/home/gpu_worker7/working/TRU-FM/logs/slurm/%j_trufm_v01_e2p_resume.err

set -euo pipefail

TRU_PROJECT=/home/gpu_worker7/working/TRU-FM
PYTHON=/home/gpu_worker7/miniconda3/envs/fm2/bin/python
DATA_DIR="$TRU_PROJECT/data/processed/tru_s1024_k120_fh60_m20_v01/parquet"
OUTPUT_DIR="$TRU_PROJECT/experiments/pretrain"
RESUME_CHECKPOINT="$OUTPUT_DIR/Mamba1MClarge_parquet_fall_mse_b32__fast_20260727_163303/checkpoints/best_model.pth"

# Preserve the environment's optional existing library path while making fm2
# libraries available to mamba-ssm and PyTorch.
export LD_LIBRARY_PATH=/home/gpu_worker7/miniconda3/envs/fm2/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}

mkdir -p "$TRU_PROJECT/logs/slurm" "$OUTPUT_DIR"
cd "$TRU_PROJECT"

SLURM_ASSIGNED_CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}
export CUDA_VISIBLE_DEVICES=0

test -f "$RESUME_CHECKPOINT"
echo "START $(date --iso-8601=seconds) | job=${SLURM_JOB_ID:-local} | host=$(hostname)"
echo "Slurm GRES index=$SLURM_ASSIGNED_CUDA_VISIBLE_DEVICES | physical CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
echo "Resume checkpoint: $RESUME_CHECKPOINT"
echo "TRU data: $DATA_DIR"
echo "Objective: paired ECG2w+PPGw reconstruction | resume at epoch 16/50"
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
  --process_title "Mamba1MC-l_b32x4_p8@TRU-E2P" \
  --device 0 \
  --resume "$RESUME_CHECKPOINT" \
  --output_dir "$OUTPUT_DIR"

echo "COMPLETE $(date --iso-8601=seconds)"
