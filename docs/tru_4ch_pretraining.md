# Four-channel TRU pretraining continuation

This experiment continues self-supervised waveform pretraining from the existing
TRU-FM checkpoint. Its objective includes ECG1w, ECG2w, ECG3w, and PPGw.
It does not use RITMO downstream waveforms, trends, or LSI labels.

## Data and channel handling

- Input: `data/processed/tru_s1024_k120_fh60_m20_v01/parquet`.
- Provenance: `data/metadata/trufilelist_exclude_ritmo_pretraining.csv`.
- Window: 1,024 samples/channel at 240 Hz (approximately 4.27 seconds).
- Require at least two valid selected channels; use all selected channels available.
- Fixed batch slots: ECG1w, ECG2w, ECG3w, PPGw.
- Missing slots have zero input, no masked reconstruction targets, and
  `channel_mask=False`; they do not contribute to loss or metrics. The recurrent
  encoder still processes fixed slots, including placeholders for missing channels.
- Per-channel standardization; random masking of 10–25% of eight-sample patches.
- Same deterministic case-hash 90/10 split with seed 42 as the existing run.
  Expanding the eligible cases does not move existing cases between splits.

The existing variable-slot collator could put different leads in the same slot
across batch rows. Reconstruction heads and metric reporting assume a consistent
channel type per slot. The opt-in `--canonical_channels` flag resolves this for
this experiment without changing older runs' defaults.

## Model and optimization

- Mamba-1 multichannel large: 24 layers, hidden dimension 1,024, patch size 8.
- Initial weights:
  `experiments/pretrain/Mamba1MClarge_parquet_fall_mse_b32__fast_20260804_135110/checkpoints/best_model.pth`.
- Warm start weights only; optimizer, scheduler, best-loss tracker and epoch reset.
- Masked MSE, equal channel weights; all encoder layers train.
- Batch 8, accumulation 16 (effective batch 128); learning rate 5e-5.
- Maximum 30 epochs, early stopping patience 6, bfloat16 CUDA training.
- Select best checkpoint by validation masked MSE; report each channel's MAE,
  RMSE, PCC and SNR. Validation masks are randomly regenerated, as in the earlier run.
- Four-channel loss is not directly comparable to the previous two-channel loss.
  Compare checkpoints using identical downstream splits and AP/AUROC afterward.

## Execution

Submit `jobs/pretrain_trufm_v01_4ch_warmstart.sh` through Slurm. It requests
`gpu_h200` / `gpu:3g.71gb:1`, 8 CPUs, and 64 GB host RAM, and preserves Slurm's
device allocation. Process title: `tru4ch@pre@warm` (15 characters).

Initially submitted job **7622**, pending for resources. At the user's request,
it was canceled and replaced with a direct run on GPU 1's unused second MIG
instance, UUID `MIG-86054c2c-ba63-5736-b7a3-ef797e6548a5`. At launch, job 7619
used GPU 0 and job 7620 used GPU 1's first MIG instance. This direct run is
outside Slurm, not a job within the `gpu_h200` partition.

Persistent session: `tmux` session `tru4ch_pre`. Direct console log:
`logs/tru4ch_pre_direct.log`. It executes the same submission script through
`bash` with the explicit MIG UUID in `CUDA_VISIBLE_DEVICES`. CUDA and Mamba
forward/backward were verified on that instance before launch.

Logs: `logs/slurm/<jobid>_tru4ch_pre.out` and `.err`.
Outputs: `experiments/pretrain_4ch_warmstart/<runid>/` with `run_config.json`,
training logs, reconstruction plots and best/latest checkpoints.

Validation: mixed-availability batch test checks channel identities and missing
target exclusion; a model backward test checks gradients in all four reconstruction
heads and no gradient in the excluded AR1 head. Existing downstream model smoke
tests also pass (six tests total).

## Verified direct-run startup

Run directory:
`experiments/pretrain_4ch_warmstart/Mamba1MClarge_parquet_fall_mse_b8_ws__fast_20261005_144145/`.
The process loaded the epoch-26 checkpoint without missing/unexpected-key warnings
and reached epoch 1, step 100 with finite loss 0.024347. GPU memory at this check
was approximately 8.1 GB.

- Eligible segments: 1,215,781 from 66,598 case groups.
- Training: 1,094,946 segments, 59,976 case groups.
- Validation: 120,835 segments, 6,622 case groups.
- Valid selected-channel counts: ECG1 1,020,817; ECG2 1,215,781;
  ECG3 1,020,826; PPG 1,187,487.
- Host signal cache: approximately 18.2 GB.
