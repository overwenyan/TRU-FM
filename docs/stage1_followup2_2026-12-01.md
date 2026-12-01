# Stage 1 patient-grouped follow-up — December 1, 2026

## 0. Setup

| Snapshot | Commit |
|---|---|
| Initial code and documentation | `6b3fe4731da1dd8aa66132030ae70c1fcfd522cb` |
| Cohort builder and overlap audit | `9b3ad7301afee10744c4a0b53ffd40df242776d0` |
| LightGBM runs | `52af258921f6d002628d32d720562e337f3ce4f2` |
| Patient-fold neural and fusion implementation | `dbb14e55e4e4335f37323257372d0be84936c960` |

Git was initialized locally with a workspace-specific author identity. Existing data, models, and logs were excluded from the initial commit.

## 1. Patient-grouped cohorts and cross-validation

| Protocol | Cases | MRNs | Cases by fold (0–4) | Patients by fold (0–4) |
|---|---:|---:|---|---|
| Occurrence | 1,151 | 1,149 | 230, 230, 231, 231, 229 | 230, 230, 230, 230, 229 |
| Occurrence + timing | 953 | 951 | 192, 190, 187, 195, 189 | 192, 190, 186, 194, 189 |

The builder retained the original fixed input boundaries, reused 792 existing read-only cache entries, and recovered all 359 previously excluded cases by skipping unusable segments. A segment must have all four channels, each with at most 50% nonfinite samples. The minimum and median retained segment counts were 29 and 70 in both cohorts. The timing subset keeps input starts 0–15 minutes after admission.

All 792 historical occurrence labels and all 614 historical timing labels and bins were reproduced on their corresponding cases.

Patients were assigned as units through a seed-42 search balancing fold case counts, timing-subset counts, and multilabel positives in both protocols. All cases from each MRN were verified to share a fold. For test fold k, validation is (k+1) modulo 5 and the remaining three folds are training. The published fold file contains case hashes and no MRNs.

| Group | Occurrence positives | Timing positives | Minimum training positives across folds, occurrence / timing |
|---|---:|---:|---:|
| Airway & Respiration | 112 | 102 | 64 / 59 |
| Blood Products | 136 | 121 | 77 / 66 |
| Bleeding Control | 15 | 12 | 7 / 5 |
| CPR | 1 | 1 | 0 / 0 |
| Cardiovascular Procedures | 0 | 0 | 0 / 0 |
| Chest Decompression | 25 | 22 | 14 / 12 |
| Damage Control Procedures | 39 | 32 | 22 / 18 |
| Neurologic Products & Procedure | 11 | 10 | 6 / 6 |
| Vascular Access & Monitoring | 124 | 106 | 70 / 61 |
| Vaso/Cardioactive Medications | 87 | 74 | 49 / 41 |

The six groups with at least 10 training positives in every fold form the common evaluation set. [Fold assignments](../data/processed/ritmo_stage1_patient_cv_2026-12-01/fold_assignments.csv) · [Cohort audit](../data/processed/ritmo_stage1_patient_cv_2026-12-01/summary.json) · [Builder](../scripts/build_stage1_patient_cv.py)

## 2. Baselines

| Protocol | Input | Seeds | Fold-mean AP ± seed SD | Fold-mean AUROC ± seed SD |
|---|---|---|---:|---:|
| occurrence | Waveform | 0, 1, 2 | 0.1744 ± 0.0049 | 0.6500 ± 0.0038 |
| occurrence | Waveform + trend | 0, 1, 2 | 0.2843 ± 0.0032 | 0.7397 ± 0.0038 |
| timing | Waveform | 0, 1, 2 | 0.1697 ± 0.0016 | 0.6397 ± 0.0030 |
| timing | Waveform + trend | 0, 1, 2 | 0.3024 ± 0.0099 | 0.7428 ± 0.0050 |

| Protocol | Input | Seed | Pooled OOF AP (95% CI) | Pooled OOF AUROC (95% CI) |
|---|---|---:|---:|---:|
| occurrence | Waveform | 0 | 0.1375 (0.1204–0.1700) | 0.6343 (0.5989–0.6699) |
| occurrence | Waveform | 1 | 0.1366 (0.1191–0.1722) | 0.6299 (0.5958–0.6667) |
| occurrence | Waveform | 2 | 0.1449 (0.1267–0.1804) | 0.6283 (0.5951–0.6641) |
| occurrence | Waveform + trend | 0 | 0.2528 (0.2269–0.2970) | 0.7144 (0.6800–0.7453) |
| occurrence | Waveform + trend | 1 | 0.2562 (0.2274–0.3008) | 0.7167 (0.6857–0.7502) |
| occurrence | Waveform + trend | 2 | 0.2505 (0.2245–0.2959) | 0.7032 (0.6674–0.7372) |
| timing | Waveform | 0 | 0.1370 (0.1187–0.1713) | 0.6209 (0.5829–0.6601) |
| timing | Waveform | 1 | 0.1370 (0.1193–0.1752) | 0.6134 (0.5762–0.6541) |
| timing | Waveform | 2 | 0.1409 (0.1205–0.1776) | 0.6298 (0.5885–0.6698) |
| timing | Waveform + trend | 0 | 0.2534 (0.2224–0.3068) | 0.7122 (0.6736–0.7528) |
| timing | Waveform + trend | 1 | 0.2785 (0.2415–0.3360) | 0.7270 (0.6891–0.7646) |
| timing | Waveform + trend | 2 | 0.2640 (0.2311–0.3191) | 0.7193 (0.6826–0.7612) |

| occurrence group | OOF positives | Wave AP | Wave AUROC | Wave + trend AP | Wave + trend AUROC |
|---|---:|---:|---:|---:|---:|
| airway respiration | 112 | 0.1387 ± 0.0152 | 0.5968 ± 0.0202 | 0.1879 ± 0.0029 | 0.6792 ± 0.0121 |
| blood products | 136 | 0.2102 ± 0.0089 | 0.6706 ± 0.0023 | 0.4845 ± 0.0086 | 0.8146 ± 0.0159 |
| chest decompression | 25 | 0.0345 ± 0.0050 | 0.5656 ± 0.0376 | 0.0298 ± 0.0018 | 0.5434 ± 0.0156 |
| damage control procedures | 39 | 0.0529 ± 0.0026 | 0.5653 ± 0.0159 | 0.0723 ± 0.0030 | 0.6185 ± 0.0183 |
| vascular access monitoring | 124 | 0.2345 ± 0.0080 | 0.6867 ± 0.0046 | 0.3828 ± 0.0115 | 0.8012 ± 0.0030 |
| vaso cardioactive medications | 87 | 0.1672 ± 0.0116 | 0.7001 ± 0.0056 | 0.3617 ± 0.0117 | 0.8116 ± 0.0137 |

| timing group | OOF positives | Wave AP | Wave AUROC | Wave + trend AP | Wave + trend AUROC |
|---|---:|---:|---:|---:|---:|
| airway respiration | 102 | 0.1550 ± 0.0013 | 0.5948 ± 0.0050 | 0.1974 ± 0.0042 | 0.6667 ± 0.0074 |
| blood products | 121 | 0.1999 ± 0.0089 | 0.6269 ± 0.0080 | 0.5049 ± 0.0090 | 0.8192 ± 0.0123 |
| chest decompression | 22 | 0.0299 ± 0.0036 | 0.5639 ± 0.0319 | 0.0344 ± 0.0049 | 0.5535 ± 0.0082 |
| damage control procedures | 32 | 0.0659 ± 0.0041 | 0.6032 ± 0.0214 | 0.1431 ± 0.0469 | 0.7044 ± 0.0312 |
| vascular access monitoring | 106 | 0.2296 ± 0.0133 | 0.6652 ± 0.0026 | 0.3790 ± 0.0133 | 0.7886 ± 0.0125 |
| vaso cardioactive medications | 74 | 0.1494 ± 0.0149 | 0.6742 ± 0.0221 | 0.3330 ± 0.0058 | 0.7846 ± 0.0049 |

The LightGBM output directory contains 60 final fold prediction files and 360 selected per-group model files. Scoring on the timing cohort is occurrence only. Fold metric means and seed SDs describe repeatability across seeds. Pooled OOF intervals use 1,000 case resamples and target pooled OOF performance. [Artifacts](../experiments/stage1_followup2_2026-12-01/lightgbm)

Slurm **29280** is queued for the pretrained waveform models and end-to-end GRU fusion after array 29275 succeeds. Slurm **29282** is queued for fully trainable random models after the original random runs. Neural training uses batch size 1 and preserves original temporal positions via a segment mask.

## 3. Trend fusion

Late fusion is queued as Slurm **29281** after array 29275 succeeds. It uses mean-pooled frozen waveform embeddings with the same handcrafted waveform and trend features. End-to-end fusion (29280) adapts the neighboring project's two-layer GRU and attention pooling design, with masked waveform pooling and concatenation. Both depend on the winner of the original-split validation comparison. The selector averages best validation scores across three seeds and both freezing variants separately per protocol. No held-out result enters that decision.

## 4. Original-split runs

| Slurm array | Purpose | Status at cohort report |
|---|---|---|
| 29275 | August versus October | Running |
| 29278 | Random encoder, occurrence | Waiting for 29275 |
| 29279 | Random encoder, timing | Waiting for 29278 |

## 5. Paired comparisons

| Matched OOF comparison | Protocol | Δ macro AP (95% CI) | Δ macro AUROC (95% CI) |
|---|---|---:|---:|
| LightGBM waveform + trend minus waveform | Occurrence | +.1135 (.0850–.1414) | +.0806 (.0494–.1100) |
| LightGBM waveform + trend minus waveform | Early arrival | +.1270 (.0964–.1608) | +.0982 (.0623–.1348) |
| TRU-FM minus waveform LightGBM | Both | Pending | Pending |
| Fusion minus waveform + trend LightGBM | Both | Pending | Pending |
| TRU-FM minus random initialization | Both | Pending | Pending |

Each bootstrap draw resamples the same cases for both configurations and all three seeds. It averages the metric across seeds before taking the difference. The paired estimates above are pooled OOF differences, so their values can differ from differences of the fold means. [Occurrence comparison](../experiments/stage1_followup2_2026-12-01/lightgbm/paired_occurrence.json) · [Early-arrival comparison](../experiments/stage1_followup2_2026-12-01/lightgbm/paired_timing.json)

## 6. Pretraining overlap

| Historical Stage 1 MRN linkage | Count |
|---|---:|
| Stage 1 patients | 790 |
| Patients with an eligible non-RITMO registry row | 28 |
| Patients with extracted pretraining segments | 27 |
| Non-RITMO source files contributing extracted segments | 29 |
| Segments requested by the sampling manifest from those patients | 580 |
| Segments found in the extracted Parquet dataset | 556 |

The audit joins Stage 1 filename stems to registry `studyid`, matches non-RITMO eligible rows by MRN, and follows account numbers into the sampling manifest and source-file hashes into Parquet. The 556 count covers extracted segments before checkpoint-specific loader filtering and train/validation allocation. [Overlap audit code](../scripts/audit_stage1_patient_overlap.py)

## Open items

- Initialization selection and original-split three-seed results depend on completion of array 29275 and the two original random arrays. Older jobs started before Git existed and have no historical commit ID.
- The new neural and fusion paths passed a synthetic CPU shape and backward smoke test. Full GPU training and the requested neural paired comparisons remain pending.
- LightGBM produces occurrence scores for both cohorts. Raw MRR applies to the neural timing heads.
