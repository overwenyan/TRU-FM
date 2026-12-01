#!/usr/bin/env python3
"""Audit TRU-FM manifest invariants and any generated Parquet shards."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from trufm.config import load_config


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/sampling_v01.yaml")
    args = parser.parse_args(); cfg = load_config(args.config, PROJECT_ROOT); out = cfg["output_dir"]
    manifest = pd.read_csv(out / "sampling_manifest_private.csv")
    min_dist = manifest.sort_values(["case_hash", "start_matlab_datenum"]).groupby("case_hash")["start_matlab_datenum"].diff() * 86400
    violations = int((min_dist.dropna() + 1e-6 < cfg["minimum_spacing_sec"]).sum())
    report = {
        "manifest_rows": len(manifest), "unique_segments": int(manifest.segment_hash.nunique()),
        "unique_cases": int(manifest.case_hash.nunique()), "duplicate_segments": int(manifest.segment_hash.duplicated().sum()),
        "spacing_violations": violations, "minimum_observed_spacing_sec": float(min_dist.min()) if min_dist.notna().any() else None,
        "first_hour_segments": int(manifest.is_first_hour.astype(bool).sum()),
        "first_hour_fraction": float(manifest.is_first_hour.astype(bool).mean()),
        "max_segments_observed_per_case": int(manifest.groupby("case_hash").size().max()),
    }
    shards = sorted((out / "parquet").glob("*.parquet"))
    report["parquet_shards"] = len(shards)
    report["parquet_rows"] = sum(pq.ParquetFile(p).metadata.num_rows for p in shards)
    report["parquet_bytes"] = sum(p.stat().st_size for p in shards)
    failures = []
    if report["duplicate_segments"]: failures.append("duplicate_segments")
    if violations: failures.append("minimum_spacing")
    if report["max_segments_observed_per_case"] > cfg["max_segments_per_file"]: failures.append("case_cap")
    report["status"] = "PASS" if not failures else "FAIL"
    report["failures"] = failures
    path = out / "audit_summary.json"; path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if not failures else 1


if __name__ == "__main__": raise SystemExit(main())
