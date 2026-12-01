#!/usr/bin/env bash
# Four-channel continuation from the existing TRU-FM checkpoint.
# Fixed slots preserve channel identity when ECG leads or PPG are missing.
# Case-hash split seed remains 42, as in the original pretraining run.
#SBATCH --job-name=tru4ch@pre@warm
#SBATCH --partition=gpu_h200
#SBATCH --gres=gpu:3g.71gb:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=/home/gpu_worker7/working/TRU-FM/logs/slurm/%j_tru4ch_pre.out
#SBATCH --error=/home/gpu_worker7/working/TRU-FM/logs/slurm/%j_tru4ch_pre.err

set -euo pipefail
TRU_PROJECT=/home/gpu_worker7/working/TRU-FM
PYTHON=/home/gpu_worker7/miniconda3/envs/fm2/bin/python
DATA_DIR="$TRU_PROJECT/data/processed/tru_s1024_k120_fh60_m20_v01/parquet"
INIT_CHECKPOINT="$TRU_PROJECT/experiments/pretrain/Mamba1MClarge_parquet_fall_mse_b32__fast_20260804_135110/checkpoints/best_model.pth"
OUTPUT_DIR="$TRU_PROJECT/experiments/pretrain_4ch_warmstart"
export LD_LIBRARY_PATH=/home/gpu_worker7/miniconda3/envs/fm2/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8

cd "$TRU_PROJECT"
test -f "$INIT_CHECKPOINT"
test -d "$DATA_DIR"
mkdir -p "$OUTPUT_DIR"
echo "Job=${SLURM_JOB_ID:-local} | allocated CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
"$PYTHON" -c "import torch; from mamba_ssm import Mamba; assert torch.cuda.is_available(); print('CUDA:', torch.cuda.get_device_name(0)); print('Free/total VRAM:', torch.cuda.mem_get_info(0))"

# Respect Slurm's device allocation; cuda:0 is the first assigned device.
# Batch 8 x accumulation 16 keeps the effective batch at 128 with 512 tokens.
"$PYTHON" -u scripts/pretrain/pretrain_mamba1_multichannel.py \
  --data_dir "$DATA_DIR" \
  --model_type mamba1 --size large \
  --patch_size 8 --window_size 1024 \
  --batch_size 8 --accum_steps 16 --lr 5e-5 \
  --num_workers 0 --cache_signals \
  --floating_mask --mask_min 0.10 --mask_max 0.25 \
  --loss_type mse --max_epochs 30 --early_stop --patience 6 \
  --include_channels "ECG1w,ECG2w,ECG3w,PPGw" \
  --canonical_channels --min_channels 2 --data_seed 42 \
  --process_title "tru4ch@pre@warm" --device 0 \
  --init_from "$INIT_CHECKPOINT" --output_dir "$OUTPUT_DIR"
