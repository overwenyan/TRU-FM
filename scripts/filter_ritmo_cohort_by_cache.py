#!/usr/bin/env python3
"""Create a trainable RITMO cohort containing only successfully cached cases."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest = pd.read_csv(args.cohort_dir / "case_manifest_private.csv")
    labels = pd.read_csv(args.cohort_dir / "labels.csv")
    cached = {path.stem for path in args.cache_dir.glob("*.npz")}
    manifest = manifest[manifest["case_hash"].isin(cached)].copy()
    labels = labels[labels["case_hash"].isin(cached)].copy()
    if len(manifest) != len(labels) or set(manifest["case_hash"]) != set(labels["case_hash"]):
        raise ValueError("cached manifest and labels do not agree")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(args.output_dir / "case_manifest_private.csv", index=False)
    labels.to_csv(args.output_dir / "labels.csv", index=False)
    label_columns = [column for column in labels if column.startswith("label_")]
    summary = {
        "source_cohort": str(args.cohort_dir),
        "cache_dir": str(args.cache_dir),
        "cached_usable_cases": len(manifest),
        "dropped_cases": int(len(pd.read_csv(args.cohort_dir / "case_manifest_private.csv")) - len(manifest)),
        "splits": {key: int(value) for key, value in labels["split"].value_counts().sort_index().items()},
        "positive_cases_by_label": {column: int(labels[column].sum()) for column in label_columns},
    }
    (args.output_dir / "cohort_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
