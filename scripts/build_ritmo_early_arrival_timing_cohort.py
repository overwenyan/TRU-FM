#!/usr/bin/env python3
"""Create a fixed-window early-arrival cohort with legacy LSI timing labels.

The local waveform cache is intentionally shared with the source cohort via a
command-line cache path at training time. This script only writes manifests
and labels; it never modifies the mounted RITMO data.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-cohort-dir", type=Path, required=True)
    parser.add_argument("--timing-labels", type=Path, required=True)
    parser.add_argument("--ritmo-root", type=Path,
                        default=Path("/home/gpu_worker7/RITMO/RITMO Phase 2 Delivery Copy"))
    parser.add_argument("--max-start-delay-minutes", type=float, default=15.0)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.max_start_delay_minutes < 0:
        raise ValueError("--max-start-delay-minutes must be non-negative")
    manifest = pd.read_csv(args.source_cohort_dir / "case_manifest_private.csv")
    timing = pd.read_csv(args.timing_labels)
    if set(manifest.case_hash) != set(timing.case_hash):
        raise ValueError("source manifest and timing labels have different cases")
    manifest["studyid"] = manifest.waveform_path.map(lambda value: Path(value).stem)
    manifest["input_start"] = pd.to_datetime(manifest.window_start_matlab_datenum - 719529, unit="D")
    demo = pd.read_csv(args.ritmo_root / "database tables" / "demo_scores.csv", encoding="latin1",
                       usecols=["studyid", "HOSPITALARRIVALTIME"])
    demo["arrival"] = pd.to_datetime(demo.HOSPITALARRIVALTIME, errors="raise")
    merged = manifest.merge(demo[["studyid", "arrival"]], on="studyid", how="left", validate="one_to_one")
    delay = (merged.input_start - merged.arrival).dt.total_seconds() / 60.0
    keep = delay.between(0, args.max_start_delay_minutes, inclusive="both")
    filtered_manifest = manifest.loc[keep].drop(columns=["studyid", "input_start"])
    filtered_labels = timing[timing.case_hash.isin(filtered_manifest.case_hash)].copy()
    if set(filtered_manifest.case_hash) != set(filtered_labels.case_hash):
        raise ValueError("filtered manifest and labels differ")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    filtered_manifest.to_csv(args.output_dir / "case_manifest_private.csv", index=False)
    filtered_labels.to_csv(args.output_dir / "labels_with_timing.csv", index=False)
    label_columns = [column for column in filtered_labels if column.startswith("label_")]
    bins = [column for column in filtered_labels if column.startswith("bin_")]
    summary = {
        "task": "in_hospital_stage1_development_10_legacy_groups",
        "source_cohort": str(args.source_cohort_dir),
        "input_start_delay_inclusive_minutes": [0, args.max_start_delay_minutes],
        "case_count": len(filtered_manifest),
        "split_counts": {key: int(value) for key, value in filtered_labels.split.value_counts().sort_index().items()},
        "positive_cases_by_legacy_group": {column: int(filtered_labels[column].sum()) for column in label_columns},
        "timed_positive_cases_by_legacy_group": {
            column: int((filtered_labels[column] >= 0).sum()) for column in bins
        },
        "cache": "reuse source cohort waveform_cache by passing --cache-dir during training",
    }
    (args.output_dir / "cohort_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
