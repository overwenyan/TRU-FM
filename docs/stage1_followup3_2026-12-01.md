# Stage 1 patient-grouped comparisons — December 1, 2026

## Slurm cohort verification

| Array | Submitted job uses | Status at verification |
|---|---|---|
| 29280 | TRU-FM waveform and GRU fusion, rebuilt occurrence and early-arrival cohorts, folds 0–4 | Pending on 29275 |
| 29281 | Frozen embeddings and late-fusion LightGBM on the same rebuilt cohorts and folds | Pending on 29275 |

Both Slurm-spooled scripts point to `data/processed/ritmo_stage1_patient_cv_2026-12-01`. The runners load fold IDs through the cohort manifest. The attribution audit checks those IDs against the published fold file and saved OOF artifacts. The rebuilt cohort has 1,151 occurrence cases and 953 early-arrival cases. [Cohort summary](../data/processed/ritmo_stage1_patient_cv_2026-12-01/summary.json) · [Fold assignments](../data/processed/ritmo_stage1_patient_cv_2026-12-01/fold_assignments.csv)

## Reporting convention

- Primary metrics are pooled OOF macro AP and macro AUROC, with percentile intervals from 1,000 case-level bootstrap resamples. Compute each seeded model's metric separately and average over the three seeds within each draw.
- Secondary metrics are the mean and sample SD across five folds, after averaging the three seed metrics within each fold.
- LightGBM waveform + trend is the primary neural comparator. Paired intervals resample the same cases for both models and all three seeds.
- Early-arrival LightGBM predicts occurrence. Its timing-bin MRR is unavailable.

## LightGBM performance

| Cohort | Inputs | Pooled AP (95% CI) | Pooled AUROC (95% CI) | Fold AP mean ± SD | Fold AUROC mean ± SD |
|---|---|---:|---:|---:|---:|
| Occurrence | Waveform | 0.1397 [0.1231, 0.1729] | 0.6308 [0.5983, 0.6633] | 0.1744 ± 0.0187 | 0.6500 ± 0.0369 |
| Occurrence | Waveform + trend | 0.2531 [0.2266, 0.2967] | 0.7114 [0.6805, 0.7421] | 0.2843 ± 0.0227 | 0.7397 ± 0.0209 |
| Early arrival | Waveform | 0.1383 [0.1209, 0.1734] | 0.6214 [0.5865, 0.6593] | 0.1697 ± 0.0132 | 0.6397 ± 0.0239 |
| Early arrival | Waveform + trend | 0.2653 [0.2315, 0.3186] | 0.7195 [0.6828, 0.7567] | 0.3024 ± 0.0306 | 0.7428 ± 0.0180 |

| Cohort | Δ macro AP (95% paired CI) | Δ macro AUROC (95% paired CI) |
|---|---:|---:|
| Occurrence | 0.1135 [0.0882, 0.1425] | 0.0806 [0.0520, 0.1100] |
| Early arrival | 0.1270 [0.0957, 0.1639] | 0.0982 [0.0615, 0.1382] |

## Per-LSI-group comparisons

Differences are waveform + trend minus waveform. The four groups outside the common training-support threshold have no trained model scores. Their counts are in the cohort summary.

### Occurrence

| LSI group | OOF positives | Wave AP | Wave + trend AP | ΔAP (95% CI) | Wave AUROC | Wave + trend AUROC | ΔAUROC (95% CI) |
|---|---:|---:|---:|---:|---:|---:|---:|
| airway respiration | 112 | 0.1387 | 0.1879 | 0.0492 [0.0152, 0.0904] | 0.5968 | 0.6792 | 0.0824 [0.0386, 0.1295] |
| blood products | 136 | 0.2102 | 0.4845 | 0.2743 [0.1972, 0.3445] | 0.6706 | 0.8146 | 0.1441 [0.0986, 0.1903] |
| chest decompression | 25 | 0.0345 | 0.0298 | -0.0047 [-0.0472, 0.0216] | 0.5656 | 0.5434 | -0.0222 [-0.1540, 0.1097] |
| damage control procedures | 39 | 0.0529 | 0.0723 | 0.0193 [-0.0118, 0.0610] | 0.5653 | 0.6185 | 0.0532 [-0.0217, 0.1254] |
| vascular access monitoring | 124 | 0.2345 | 0.3828 | 0.1482 [0.0833, 0.2220] | 0.6867 | 0.8012 | 0.1145 [0.0746, 0.1554] |
| vaso cardioactive medications | 87 | 0.1672 | 0.3617 | 0.1945 [0.1234, 0.2812] | 0.7001 | 0.8116 | 0.1115 [0.0628, 0.1650] |
| Bleeding Control | 15 | — | — | — | — | — | — |
| CPR | 1 | — | — | — | — | — | — |
| Cardiovascular Procedures | 0 | — | — | — | — | — | — |
| Neurologic Products & Procedure | 11 | — | — | — | — | — | — |

### Early arrival

| LSI group | OOF positives | Wave AP | Wave + trend AP | ΔAP (95% CI) | Wave AUROC | Wave + trend AUROC | ΔAUROC (95% CI) |
|---|---:|---:|---:|---:|---:|---:|---:|
| airway respiration | 102 | 0.1550 | 0.1974 | 0.0425 [0.0058, 0.0904] | 0.5948 | 0.6667 | 0.0720 [0.0221, 0.1261] |
| blood products | 121 | 0.1999 | 0.5049 | 0.3050 [0.2240, 0.3852] | 0.6269 | 0.8192 | 0.1922 [0.1349, 0.2509] |
| chest decompression | 22 | 0.0299 | 0.0344 | 0.0045 [-0.0154, 0.0321] | 0.5639 | 0.5535 | -0.0103 [-0.1555, 0.1359] |
| damage control procedures | 32 | 0.0659 | 0.1431 | 0.0771 [0.0111, 0.1756] | 0.6032 | 0.7044 | 0.1011 [0.0310, 0.1738] |
| vascular access monitoring | 106 | 0.2296 | 0.3790 | 0.1494 [0.0758, 0.2242] | 0.6652 | 0.7886 | 0.1235 [0.0743, 0.1715] |
| vaso cardioactive medications | 74 | 0.1494 | 0.3330 | 0.1835 [0.0959, 0.2777] | 0.6742 | 0.7846 | 0.1105 [0.0537, 0.1693] |
| Bleeding Control | 12 | — | — | — | — | — | — |
| CPR | 1 | — | — | — | — | — | — |
| Cardiovascular Procedures | 0 | — | — | — | — | — | — |
| Neurologic Products & Procedure | 10 | — | — | — | — | — | — |

## Top 20 waveform + trend features per cohort

Importance is mean absolute TreeSHAP on held-out cases, in raw LightGBM log-odds units, averaged over cases, six modeled LSI groups and three seeds. Rank is global within each cohort and rows are grouped by source. Waveform amplitude statistics use normalized waveform units. The feature set includes no shock index variable.

### Occurrence

| Source | Rank | Feature | Mean absolute SHAP |
|---|---:|---|---:|
| Waveform | 1 | PPG peak interval SD | 0.1203 |
| Waveform | 2 | ECG1 mean absolute step | 0.1143 |
| Waveform | 3 | PPG max | 0.0974 |
| Waveform | 6 | ECG1 P95–P05 amplitude | 0.0884 |
| Waveform | 8 | ECG2 peak rate | 0.0859 |
| Waveform | 10 | ECG3 max | 0.0837 |
| Waveform | 11 | PPG P95–P05 amplitude | 0.0817 |
| Waveform | 12 | ECG1 min | 0.0803 |
| Waveform | 14 | PPG min | 0.0752 |
| Waveform | 15 | ECG2 min | 0.0742 |
| Waveform | 17 | ECG3 min | 0.0703 |
| Waveform | 18 | ECG3 P95–P05 amplitude | 0.0700 |
| Waveform | 19 | ECG3 mean | 0.0685 |
| Waveform | 20 | ECG1 segment mean slope | 0.0665 |
| Trend | 4 | end-tidal CO2 min | 0.0932 |
| Trend | 5 | end-tidal CO2 mean | 0.0911 |
| Trend | 7 | NBP mean min | 0.0867 |
| Trend | 9 | end-tidal CO2 SD | 0.0855 |
| Trend | 13 | HR SD | 0.0775 |
| Trend | 16 | NBP systolic min | 0.0714 |

### Early arrival

| Source | Rank | Feature | Mean absolute SHAP |
|---|---:|---|---:|
| Waveform | 1 | PPG peak interval SD | 0.1133 |
| Waveform | 2 | ECG1 mean absolute step | 0.1116 |
| Waveform | 4 | ECG2 peak rate | 0.1090 |
| Waveform | 5 | ECG1 max | 0.1058 |
| Waveform | 6 | ECG1 P95–P05 amplitude | 0.1040 |
| Waveform | 9 | ECG1 min | 0.0907 |
| Waveform | 10 | PPG max | 0.0869 |
| Waveform | 11 | ECG3 max | 0.0862 |
| Waveform | 12 | PPG P95–P05 amplitude | 0.0832 |
| Waveform | 14 | ECG3 min | 0.0808 |
| Waveform | 16 | ECG1 segment mean slope | 0.0754 |
| Waveform | 18 | ECG2 min | 0.0711 |
| Waveform | 19 | PPG min | 0.0707 |
| Waveform | 20 | ECG3 mean absolute step | 0.0654 |
| Trend | 3 | end-tidal CO2 min | 0.1108 |
| Trend | 7 | end-tidal CO2 mean | 0.0965 |
| Trend | 8 | HR SD | 0.0920 |
| Trend | 13 | end-tidal CO2 SD | 0.0824 |
| Trend | 15 | NBP mean min | 0.0765 |
| Trend | 17 | HR max | 0.0721 |

## Reproduction

The LightGBM attribution and paired comparison ran locally on CPU at commit `81361c52fcd4d6fc9f054bc53502a8c4e02138ee`. The same case order, labels, and fold IDs were verified across both modalities and all seeds. Models were restored from the selected per-fold LightGBM text checkpoints.

```bash
env PYTHONPATH=experiments/stage1_followup_2026-12-01/deps \
    LD_LIBRARY_PATH=/home/gpu_worker7/miniconda3/envs/fm2/lib OMP_NUM_THREADS=2 \
    /home/gpu_worker7/miniconda3/envs/fm2/bin/python scripts/analyze_stage1_lightgbm.py \
    data/processed/ritmo_stage1_patient_cv_2026-12-01 \
    experiments/stage1_followup2_2026-12-01/lightgbm \
    experiments/stage1_followup3_2026-12-01
```

The CPU-only collector (Slurm 29283) is queued to append the neural and fusion tables after arrays 29280, 29281, and 29282 terminate. It verifies matched OOF cases, labels and folds and lists missing prediction files if runs fail.
