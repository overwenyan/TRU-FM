#!/usr/bin/env python3
"""Merge resumable LSI-group cohort batches into one globally split cohort."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from trufm.ritmo_lsi_groups import GROUP_COLUMNS, stratified_case_splits


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--batches-dir", type=Path,
        default=PROJECT_ROOT / "data/processed/ritmo_lsi_group_batches",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=PROJECT_ROOT / "data/processed/ritmo_lsi_group_v01",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    batch_dirs = sorted(path for path in args.batches_dir.glob("batch_*") if path.is_dir())
    if not batch_dirs:
        raise FileNotFoundError(f"no batch directories found in {args.batches_dir}")
    labels = pd.concat([pd.read_csv(path / "labels.csv") for path in batch_dirs], ignore_index=True)
    manifest = pd.concat(
        [pd.read_csv(path / "case_manifest_private.csv") for path in batch_dirs], ignore_index=True
    )
    if labels["case_hash"].duplicated().any() or manifest["case_hash"].duplicated().any():
        raise ValueError("batch case hashes overlap")
    if set(labels["case_hash"]) != set(manifest["case_hash"]):
        raise ValueError("labels and waveform manifests contain different cases")
    labels = labels.drop(columns=["split"])
    manifest = manifest.drop(columns=["split"])
    labels["split"] = stratified_case_splits(labels, seed=args.seed)
    manifest = manifest.merge(labels[["case_hash", "split"]], on="case_hash", validate="one_to_one")
    manifest = manifest[
        ["case_hash", "split", "waveform_path", "window_start_matlab_datenum",
         "segment_count", "segment_samples", "sample_rate_hz"]
    ]
    labels = labels[
        ["case_hash", "split", "any_inhospital_lsi", "inhospital_lsi_event_count", *GROUP_COLUMNS.values()]
    ]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    labels.to_csv(args.output_dir / "labels.csv", index=False)
    manifest.to_csv(args.output_dir / "case_manifest_private.csv", index=False)
    summary = {
        "task": "exploratory_case_level_inhospital_lsi_group_classification",
        "not_valid_for": "future_lsi_prediction_or_time_localization",
        "input": {"channels": ["ECG2w", "PPGw"], "segment_count": int(manifest.segment_count.iloc[0]),
                  "segment_samples": int(manifest.segment_samples.iloc[0]),
                  "sample_rate_hz": float(manifest.sample_rate_hz.iloc[0])},
        "batches_merged": len(batch_dirs),
        "cases_with_usable_ecg2_ppg": len(labels),
        "positive_cases": int(labels.any_inhospital_lsi.sum()),
        "controls": int((labels.any_inhospital_lsi == 0).sum()),
        "groups": {group: int(labels[column].sum()) for group, column in GROUP_COLUMNS.items()},
        "splits": {key: int(value) for key, value in labels.split.value_counts().sort_index().items()},
    }
    (args.output_dir / "cohort_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
