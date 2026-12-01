# Stage 1 follow-up — December 1, 2026

## A. Existing-result uncertainty

Percentile intervals use 1,000 case-level bootstrap draws (seed 42). Each draw uses the same sampled cases across labels and configurations on the same cohort. Group AP and MRR are omitted when no sampled positives exist, and AUROC requires both classes. These intervals measure held-out case sampling variability for a fixed checkpoint. Training-seed SD is unavailable for these historical single runs.

| Configuration | Historical runs | Macro AP (95% CI) | Macro AUROC (95% CI) | Raw MRR (95% CI) |
|---|---:|---:|---:|---:|
| Occurrence, frozen | 1 | 0.2016 (0.1379–0.3590) | 0.6726 (0.5513–0.7687) | — |
| Occurrence, partial finetune | 1 | 0.2840 (0.1985–0.4592) | 0.7227 (0.6076–0.8114) | — |
| Timing, partial finetune | 1 | 0.3894 (0.2146–0.6267) | 0.7276 (0.5554–0.8546) | 0.3645 (0.2840–0.4793) |
| Timing, frozen | 1 | 0.3237 (CI unavailable) | 0.6832 (CI unavailable) | 0.3485 (CI unavailable) |

The frozen timing checkpoint was deleted during checkpoint cleanup and no case-level predictions were found. Its point estimates come from the original metrics JSON.

| Frozen timing group | Test positives | AP | AUROC |
|---|---:|---:|---:|
| Airway & Respiration | 11 | .2280 | .6420 |
| Blood Products | 11 | .5779 | .8295 |
| Bleeding Control | 1 | — | — |
| CPR | 0 | — | — |
| Cardiovascular Procedures | 0 | — | — |
| Chest Decompression | 2 | .0884 | .6461 |
| Damage Control Procedures | 4 | .2891 | .5316 |
| Neurologic Products & Procedure | 0 | — | — |
| Vascular Access & Monitoring | 12 | .1759 | .5612 |
| Vaso/Cardioactive Medications | 10 | .5831 | .8889 |

[Original frozen timing metrics](../experiments/ritmo_s1_early15_timing_frozen/20260922_091305/metrics.json)

### Occurrence, frozen

[Results and provenance](../experiments/stage1_followup_2026-12-01/occurrence_frozen.json)

| Group | Test positives | AP | AUROC |
|---|---:|---:|---:|
| airway respiration | 11 | 0.1525 | 0.5225 |
| blood products | 13 | 0.3392 | 0.7415 |
| bleeding control | 1 | — | — |
| cpr | 0 | — | — |
| cardiovascular procedures | 0 | — | — |
| chest decompression | 2 | 0.0444 | 0.6528 |
| damage control procedures | 5 | 0.2066 | 0.7429 |
| neurologic products procedure | 0 | — | — |
| vascular access monitoring | 14 | 0.3168 | 0.7359 |
| vaso cardioactive medications | 12 | 0.1502 | 0.6403 |

### Occurrence, partial finetune

[Results and provenance](../experiments/stage1_followup_2026-12-01/occurrence_pft1.json)

| Group | Test positives | AP | AUROC |
|---|---:|---:|---:|
| airway respiration | 11 | 0.2152 | 0.6143 |
| blood products | 13 | 0.5070 | 0.8017 |
| bleeding control | 1 | — | — |
| cpr | 0 | — | — |
| cardiovascular procedures | 0 | — | — |
| chest decompression | 2 | 0.0910 | 0.7454 |
| damage control procedures | 5 | 0.2877 | 0.7676 |
| neurologic products procedure | 0 | — | — |
| vascular access monitoring | 14 | 0.4378 | 0.7619 |
| vaso cardioactive medications | 12 | 0.1654 | 0.6454 |

### Timing, partial finetune

[Results and provenance](../experiments/stage1_followup_2026-12-01/timing_pft.json)

| Group | Test positives | AP | AUROC |
|---|---:|---:|---:|
| airway respiration | 11 | 0.2034 | 0.5875 |
| blood products | 11 | 0.5888 | 0.8341 |
| bleeding control | 1 | — | — |
| cpr | 0 | — | — |
| cardiovascular procedures | 0 | — | — |
| chest decompression | 2 | 0.1137 | 0.5787 |
| damage control procedures | 4 | 0.4573 | 0.7787 |
| neurologic products procedure | 0 | — | — |
| vascular access monitoring | 12 | 0.4543 | 0.7236 |
| vaso cardioactive medications | 10 | 0.5189 | 0.8630 |

### Reproduction

```bash
LD_LIBRARY_PATH=/home/gpu_worker7/miniconda3/envs/fm2/lib /home/gpu_worker7/miniconda3/envs/fm2/bin/python experiments/stage1_followup_2026-12-01/experiment_a.py occurrence
# Slurm job 29274
export LD_LIBRARY_PATH=/home/gpu_worker7/miniconda3/envs/fm2/lib PYTHONPATH=.
/home/gpu_worker7/miniconda3/envs/fm2/bin/python experiments/stage1_followup_2026-12-01/experiment_a.py timing
```

The checkout has no .git directory, so a commit ID was unavailable. Occurrence used saved predictions and had no Slurm job.

## B. October four-channel initialization

The October run stopped before validating epoch 14. The direct log records a PyTorch CUDA caching allocator internal assertion followed by process abort. Best validated epoch was 13, with validation MSE 0.014210. [Pretraining log](../logs/tru4ch_pre_direct.log)

| Epoch | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Val MSE | .017350 | .016675 | .016512 | .016136 | .015843 | .015602 | .015394 | .014993 | .015165 | .014539 | .014485 | .014249 | .014210 |

Slurm array **29275** pairs August and October initialization under each protocol and freezing strategy with seeds 0, 1, and 2. Each job records its configuration and saves one held-out prediction set after validation selection. No seed-aggregate results are available yet.

## C. Baselines

Random initialization is queued as Slurm arrays **29278** (occurrence) and **29279** (timing) with seeds 0, 1, and 2. The full encoder is trainable and batch size is reduced to one for memory. The jobs have not yet produced test metrics.

LightGBM uses one binary model per supported group. It tunes tree count and leaf count on validation AP. The waveform features come from the normalized Stage 1 cache, so amplitude and summary statistics are in normalized units. Peak-derived rates and variability are heuristic features. The trend variant selects numeric samples with timestamps strictly inside the same input window (including the start and excluding the end). Both models predict occurrence on each cohort. GBT timing-bin prediction is unavailable.


### Completed LightGBM runs

| Input and cohort | Seeds | Macro AP mean ± SD | Macro AUROC mean ± SD | Raw MRR |
|---|---|---:|---:|---|
| Waveform, occurrence cohort | 0, 1, 2 | 0.2714 ± 0.0433 | 0.7006 ± 0.0021 | — |
| Waveform, early-arrival cohort | 0, 1, 2 | 0.2317 ± 0.0363 | 0.6411 ± 0.0233 | — |

| Cohort | Seed | Macro AP (95% CI) | Macro AUROC (95% CI) |
|---|---:|---:|---:|
| Waveform, occurrence cohort | 0 | 0.2436 (0.1695–0.4255) | 0.7023 (0.6033–0.7896) |
| Waveform, occurrence cohort | 1 | 0.3213 (0.1807–0.4988) | 0.7012 (0.6029–0.7876) |
| Waveform, occurrence cohort | 2 | 0.2494 (0.1714–0.3854) | 0.6982 (0.6023–0.7815) |
| Waveform, early-arrival cohort | 0 | 0.1924 (0.1208–0.3603) | 0.6265 (0.5052–0.7400) |
| Waveform, early-arrival cohort | 1 | 0.2389 (0.1139–0.3900) | 0.6288 (0.5111–0.7369) |
| Waveform, early-arrival cohort | 2 | 0.2639 (0.1441–0.4306) | 0.6680 (0.5543–0.7722) |

| Waveform, occurrence cohort group | Test positives | AP mean ± SD | AUROC mean ± SD |
|---|---:|---:|---:|
| airway respiration | 11 | 0.1950 ± 0.0099 | 0.7068 ± 0.0068 |
| blood products | 13 | 0.2792 ± 0.0223 | 0.5942 ± 0.0032 |
| bleeding control | 1 | — | — |
| cpr | 0 | — | — |
| cardiovascular procedures | 0 | — | — |
| chest decompression | 2 | 0.2590 ± 0.2354 | 0.7593 ± 0.0526 |
| damage control procedures | 5 | 0.0844 ± 0.0102 | 0.6476 ± 0.0284 |
| neurologic products procedure | 0 | — | — |
| vascular access monitoring | 14 | 0.4579 ± 0.0339 | 0.7698 ± 0.0062 |
| vaso cardioactive medications | 12 | 0.3532 ± 0.1051 | 0.7256 ± 0.0315 |

| Waveform, early-arrival cohort group | Test positives | AP mean ± SD | AUROC mean ± SD |
|---|---:|---:|---:|
| airway respiration | 11 | 0.2829 ± 0.0174 | 0.6648 ± 0.0521 |
| blood products | 11 | 0.1507 ± 0.0158 | 0.5856 ± 0.0329 |
| bleeding control | 1 | — | — |
| cpr | 0 | — | — |
| cardiovascular procedures | 0 | — | — |
| chest decompression | 2 | 0.4034 ± 0.1926 | 0.6199 ± 0.0117 |
| damage control procedures | 4 | 0.0885 ± 0.0121 | 0.6226 ± 0.0518 |
| neurologic products procedure | 0 | — | — |
| vascular access monitoring | 12 | 0.3343 ± 0.0278 | 0.7834 ± 0.0381 |
| vaso cardioactive medications | 10 | 0.1305 ± 0.0102 | 0.5704 ± 0.0405 |

### LightGBM with aligned trends

At least one selected trend channel had an in-window sample in all 792 cases (556 train, 126 validation, 110 test). [Coverage](../experiments/stage1_followup_2026-12-01/trend_coverage.json)

| Cohort | Seeds | AP mean ± SD | AUROC mean ± SD |
|---|---|---:|---:|
| Occurrence | 0, 1, 2 | 0.3999 ± 0.0268 | 0.7674 ± 0.0161 |
| Early arrival | 0, 1, 2 | 0.3935 ± 0.0112 | 0.7436 ± 0.0185 |

| Cohort | Seed | Macro AP (95% CI) | Macro AUROC (95% CI) |
|---|---:|---:|---:|
| Occurrence | 0 | 0.3695 (0.2535–0.5767) | 0.7802 (0.6706–0.8718) |
| Occurrence | 1 | 0.4096 (0.2611–0.5881) | 0.7493 (0.6310–0.8522) |
| Occurrence | 2 | 0.4205 (0.2735–0.5986) | 0.7726 (0.6599–0.8661) |
| Early arrival | 0 | 0.3808 (0.2161–0.5736) | 0.7284 (0.5930–0.8540) |
| Early arrival | 1 | 0.3980 (0.2388–0.5856) | 0.7382 (0.6087–0.8597) |
| Early arrival | 2 | 0.4018 (0.2425–0.5825) | 0.7642 (0.6565–0.8620) |

| Occurrence group | Test positives | AP mean ± SD | AUROC mean ± SD |
|---|---:|---:|---:|
| airway respiration | 11 | 0.1917 ± 0.0132 | 0.7257 ± 0.0156 |
| blood products | 13 | 0.5165 ± 0.0230 | 0.7740 ± 0.0286 |
| bleeding control | 1 | — | — |
| cpr | 0 | — | — |
| cardiovascular procedures | 0 | — | — |
| chest decompression | 2 | 0.4297 ± 0.1446 | 0.6528 ± 0.0202 |
| damage control procedures | 5 | 0.0813 ± 0.0128 | 0.6279 ± 0.0696 |
| neurologic products procedure | 0 | — | — |
| vascular access monitoring | 14 | 0.5347 ± 0.0213 | 0.8901 ± 0.0065 |
| vaso cardioactive medications | 12 | 0.6453 ± 0.0362 | 0.9337 ± 0.0060 |

| Early arrival group | Test positives | AP mean ± SD | AUROC mean ± SD |
|---|---:|---:|---:|
| airway respiration | 11 | 0.2200 ± 0.0243 | 0.6856 ± 0.0372 |
| blood products | 11 | 0.4932 ± 0.0162 | 0.7352 ± 0.0335 |
| bleeding control | 1 | — | — |
| cpr | 0 | — | — |
| cardiovascular procedures | 0 | — | — |
| chest decompression | 2 | 0.5138 ± 0.0035 | 0.5899 ± 0.0935 |
| damage control procedures | 4 | 0.1047 ± 0.0042 | 0.6935 ± 0.0142 |
| neurologic products procedure | 0 | — | — |
| vascular access monitoring | 12 | 0.5548 ± 0.0629 | 0.8632 ± 0.0148 |
| vaso cardioactive medications | 10 | 0.4747 ± 0.0126 | 0.8942 ± 0.0168 |

## D. Cohort loss audit

The read-only recheck reproduced the failure of all 359 excluded cases. First failure is counted in the original segment/channel order. Any failure can count a case more than once.

| Failure reason | First failure | Any failure |
|---|---:|---:|
| More than 20% nonfinite, some finite | 292 | 345 |
| All samples nonfinite | 67 | 92 |
| Missing or incompatible channel | 0 | 0 |
| Segment unavailable | 0 | 0 |
| Read error | 0 | 0 |

| Recovery policy | Cases recovered | Resulting cases |
|---|---:|---:|
| Mask wholly missing channels, require at least two valid channels per segment | 0 | 792 |
| Allow up to 50% nonfinite per segment/channel, preserve all four channels | 142 | 934 |

This mask simulation addresses entirely missing channels. Masking individual corrupt segments is a separate policy. The relaxed-threshold simulation preserves existing windows and split assignments.

| Group | Masking train/val/test positives | 50% threshold train/val/test positives |
|---|---:|---:|
| airway respiration | 51/14/11 | 58/16/13 |
| blood products | 63/15/13 | 73/19/16 |
| bleeding control | 9/0/1 | 9/1/1 |
| cpr | 0/0/0 | 0/0/0 |
| cardiovascular procedures | 0/0/0 | 0/0/0 |
| chest decompression | 13/2/2 | 16/3/4 |
| damage control procedures | 16/7/5 | 18/7/5 |
| neurologic products procedure | 6/3/0 | 6/4/1 |
| vascular access monitoring | 61/12/14 | 69/16/18 |
| vaso cardioactive medications | 42/6/12 | 46/9/14 |

[Aggregate audit output](../experiments/stage1_followup_2026-12-01/cohort_audit.json) · [Audit code](../experiments/stage1_followup_2026-12-01/cohort_audit.py)
