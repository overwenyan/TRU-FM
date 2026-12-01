# Stage 1 patient-grouped follow-up — December 1, 2026

## 0. Setup

| Snapshot | Commit |
|---|---|
| Initial code and documentation | `6b3fe4731da1dd8aa66132030ae70c1fcfd522cb` |
| Cohort builder and overlap audit | `9b3ad7301afee10744c4a0b53ffd40df242776d0` |

Git was initialized locally with a workspace-specific author identity. Existing data, models, and logs were excluded from the initial commit.

## 1. Patient-grouped cohorts and cross-validation

| Protocol | Cases | MRNs | Cases by fold (0–4) | Patients by fold (0–4) |
|---|---:|---:|---|---|
| Occurrence | 1,151 | 1,149 | 230, 230, 231, 231, 229 | 230, 230, 230, 230, 229 |
| Occurrence + timing | 953 | 951 | 192, 190, 187, 195, 189 | 192, 190, 186, 194, 189 |

The builder retained the original fixed input boundaries, reused 792 existing read-only cache entries, and recovered all 359 previously excluded cases by skipping unusable segments. A segment must have all four channels, each with at most 50% nonfinite samples. The minimum and median retained segment counts were 29 and 70 in both cohorts. The timing subset keeps input starts 0–15 minutes after admission.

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

LightGBM can run independently of initialization selection. Neural model results are pending.

## 3. Trend fusion

Initialization selection is pending. The GRU trend encoder reference was located in the neighboring project's `src/models/wave_trend_fusion.py`.

## 4. Original-split runs

| Slurm array | Purpose | Status at cohort report |
|---|---|---|
| 29275 | August versus October | Running |
| 29278 | Random encoder, occurrence | Waiting for 29275 |
| 29279 | Random encoder, timing | Waiting for 29278 |

## 5. Paired comparisons

Pending matched out-of-fold predictions.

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
