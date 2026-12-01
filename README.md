# TRU-FM

Foundation-model development for Trauma Resuscitation Unit waveforms. Raw data
remain read-only at `/home/gpu_worker7/VScutTRU`; this repository stores code,
metadata, manifests, and derived reports only.

## Environment

Use the existing CSICU-FM conda environment:

```bash
conda activate fm2
cd ~/working/TRU-FM
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
jupyter lab
```

The initial audit notebook is `notebooks/01_tru_metadata_waveform_statistics.ipynb`.
The equivalent command-line audit is:

```bash
python -m trufm.statistics \
  --csv data/metadata/trufilelist_exclude_ritmo_pretraining.csv \
  --waveform-root /home/gpu_worker7/VScutTRU \
  --sample-size 200
```

To regenerate only the exhaustive CSV report, add `--skip-waveforms`.

Metadata statistics are exhaustive. Waveform inspection is stratified and
sampled by default to avoid excessive reads from the network mount.

## RITMO downstream task

The canonical life-saving-intervention task definition, window boundaries, and
model output shapes are documented in `docs/ritmo_downstream.md`. Machine-
readable parameters live in `configs/ritmo_downstream.yaml`; target/window
builders and temporal aggregation heads live in `src/trufm/ritmo.py` and
`src/models/ritmo_downstream.py`.

### Exploratory in-hospital LSI-group baseline

The initial waveform-only baseline is deliberately separate from the official
time-aligned prediction tasks. It predicts the multi-label set of delivered
in-hospital `lsi_group` categories from the first usable ECG2/PPG recording
window in a case. It is an association/classification experiment, not future
LSI prediction, because the current delivery has no validated
clinical-to-waveform clock crosswalk.

Build its local cohort manifest (the mounted source data are only read):

```bash
python scripts/build_ritmo_lsi_group_cohort.py
```

It writes `data/processed/ritmo_lsi_group_v01/labels.csv` and a private
waveform-path manifest. The cohort denominator comes from Phase-2
`demo_scores.csv`; `LSI.csv` supplies only the in-hospital group labels, so
cases with no in-hospital LSI are retained as controls.

Run the initial frozen-encoder probe on a CUDA machine:

```bash
python scripts/finetune/finetune_ritmo_lsi_groups.py
```

## Sampling v01

The first semi-random dataset is `tru_s1024_k120_fh60_m20_v01`:

- 1,024 samples per segment at 240 Hz
- at least 120 seconds between starts from the same file
- target 60% of segments in the first recording hour
- at most 20 segments per file
- ECG2w required; ECG1w, ECG3w, PPGw, and AR1w optional

Run the controlled stages separately:

```bash
bash jobs/sample_trufm_v01.sh manifest-smoke
bash jobs/sample_trufm_v01.sh extract-smoke
# After reviewing the smoke audit:
bash jobs/sample_trufm_v01.sh manifest-full
bash jobs/sample_trufm_v01.sh extract-full
```

Outputs are placed under `data/processed/tru_s1024_k120_fh60_m20_v01/`.
Each Python stage writes a timestamped, human-readable log under `logs/`.


# Data preparataion
## Folders related to the LSI labels under `~/RITMO/`

1. `RITMO Phase 0 Delivery Copy`
under `vs/inhos` there are waveform and trend and `studyid` related
in-hopspital, predict inhos ones

2. `RITMO Phase 1 Deidentified Part 1` (.csv) and `RITMO Phase 1 Delivery Part 1 vs` (.mat)
in `vs` data, cleaned, always use the `inH` 
part 2 is the same
`RITMO Phase 1 Deidentified Part 2`
`RITMO Phase 1 Delivery Part 2 vs`

3. `RITMO Phase 2 Delivery Copy`

`database tables` and `vs` 

currently classify the `group-lsi` 
