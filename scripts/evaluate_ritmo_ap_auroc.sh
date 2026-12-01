#!/usr/bin/env bash
# Reevaluate the original validation-selected checkpoints without retraining.
set -euo pipefail
cd /home/gpu_worker7/working/TRU-FM
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH=.:src
ritmo_python=/home/gpu_worker7/miniconda3/envs/fm2/bin/python
for ritmo_spec in \
  '4ch_imputed_pft1_b8/20260915_112409 4ch' \
  '4ch_imputed_frozen_b8/20260914_210111 4ch' \
  'ecg2ppg_imputed_frozen_b8/20260915_151541 ecg2ppg'
do
  read -r ritmo_run ritmo_channels <<< "$ritmo_spec"
  ritmo_cohort="data/processed/ritmo_inh_stage1_${ritmo_channels}_imputed_v01"
  "$ritmo_python" -u scripts/finetune/finetune_ritmo_lsi_groups.py \
    --cohort-dir "$ritmo_cohort" --cache-dir "$ritmo_cohort/waveform_cache" \
    --evaluate-checkpoint "experiments/ritmo_phase2_${ritmo_run}/best_model.pth" \
    --output-dir "experiments/ritmo_ap_auroc/${ritmo_run}" \
    --device cuda:0 --batch-size 8 --num-workers 2
done
