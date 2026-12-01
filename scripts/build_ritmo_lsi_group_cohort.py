#!/usr/bin/env python3
"""Build a case-level ECG2+PPG cohort for exploratory in-hospital LSI groups.

The output intentionally contains no clinical event timestamps.  It is not a
future-event prediction dataset and must not be used as a substitute for the
time-aligned RITMO tasks.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path, PureWindowsPath

import h5py
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from trufm.mat_reader import channel_intervals
from trufm.ritmo_lsi_groups import (
    GROUP_COLUMNS,
    build_case_level_labels,
    stratified_case_splits,
)

DEFAULT_TABLES = Path("/home/gpu_worker7/RITMO/RITMO Phase 2 Delivery Copy/database tables")
DEFAULT_WAVEFORM_ROOT = Path("/home/gpu_worker7/VScutTRU/waveform")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables-dir", type=Path, default=DEFAULT_TABLES)
    parser.add_argument(
        "--metadata", type=Path,
        default=PROJECT_ROOT / "data/metadata/trufilelist_exclude_ritmo_pretraining.csv",
    )
    parser.add_argument("--waveform-root", type=Path, default=DEFAULT_WAVEFORM_ROOT)
    parser.add_argument(
        "--output-dir", type=Path,
        default=PROJECT_ROOT / "data/processed/ritmo_lsi_group_v01",
    )
    parser.add_argument("--segment-count", type=int, default=70)
    parser.add_argument("--segment-samples", type=int, default=1024)
    parser.add_argument("--sample-rate-hz", type=float, default=240.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--start-case", type=int, default=0, help="zero-based offset for resumable batches")
    parser.add_argument("--max-cases", type=int, default=0, help="smoke-test limit only")
    return parser.parse_args()


def intersect_intervals(
    left: list[tuple[float, float]], right: list[tuple[float, float]]
) -> list[tuple[float, float]]:
    result: list[tuple[float, float]] = []
    left = sorted(left)
    right = sorted(right)
    i = j = 0
    while i < len(left) and j < len(right):
        start = max(left[i][0], right[j][0])
        end = min(left[i][1], right[j][1])
        if start <= end:
            result.append((start, end))
        if left[i][1] <= right[j][1]:
            i += 1
        else:
            j += 1
    return result


def first_valid_pair(item: tuple[str, list[str], float]) -> dict[str, object]:
    case_hash, candidates, input_seconds = item
    for candidate in candidates:
        try:
            with h5py.File(candidate, "r") as handle:
                ecg = channel_intervals(handle, "ECG2w", window_sec=input_seconds)
                ppg = channel_intervals(handle, "PPGw", window_sec=input_seconds)
            paired = intersect_intervals(ecg, ppg)
            if paired:
                # The association baseline needs a deterministic usable initial
                # recording, not a clinical-time-aligned case origin.  Stop at
                # the first lexical metadata candidate to avoid opening every
                # recording in a long case across the network mount.
                return {
                    "case_hash": case_hash,
                    "usable": True,
                    "window_start_matlab_datenum": paired[0][0],
                    "waveform_path": candidate,
                }
        except (OSError, ValueError):
            continue
    return {"case_hash": case_hash, "usable": False}


def main() -> int:
    args = parse_args()
    if args.segment_count < 1 or args.segment_samples < 1 or args.sample_rate_hz <= 0:
        raise ValueError("segment parameters must be positive")
    input_seconds = args.segment_count * args.segment_samples / args.sample_rate_hz
    tables = args.tables_dir
    demo = pd.read_csv(tables / "demo_scores.csv", usecols=["studyid"])
    lsi = pd.read_csv(tables / "LSI.csv")
    labels = build_case_level_labels(demo["studyid"], lsi)

    metadata = pd.read_csv(args.metadata, usecols=["studyid", "file_path", "year"])
    metadata = metadata.dropna(subset=["studyid", "file_path", "year"]).copy()
    metadata["resolved_path"] = [
        str(args.waveform_root / str(int(year)) / PureWindowsPath(path).name)
        for year, path in zip(metadata["year"], metadata["file_path"])
    ]
    candidates = metadata.groupby("studyid", sort=False)["resolved_path"].agg(
        lambda paths: sorted(set(paths))
    )
    labels["candidates"] = labels["studyid"].map(candidates)
    labels = labels[labels["candidates"].notna()].copy()
    if args.start_case < 0:
        raise ValueError("--start-case must be non-negative")
    labels = labels.iloc[args.start_case :].copy()
    if args.max_cases:
        labels = labels.head(args.max_cases).copy()

    items = [
        (row.case_hash, row.candidates, input_seconds)
        for row in labels[["case_hash", "candidates"]].itertuples(index=False)
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        coverage = pd.DataFrame(pool.map(first_valid_pair, items, chunksize=4))
    labels = labels.merge(coverage, on="case_hash", validate="one_to_one")
    labels = labels[labels["usable"]].drop(columns=["usable", "candidates"])
    labels["split"] = stratified_case_splits(labels, seed=args.seed)

    manifest_columns = [
        "case_hash", "split", "waveform_path", "window_start_matlab_datenum"
    ]
    manifest = labels[manifest_columns].copy()
    manifest["segment_count"] = args.segment_count
    manifest["segment_samples"] = args.segment_samples
    manifest["sample_rate_hz"] = args.sample_rate_hz
    public_labels = labels[
        ["case_hash", "split", "any_inhospital_lsi", "inhospital_lsi_event_count", *GROUP_COLUMNS.values()]
    ].copy()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(args.output_dir / "case_manifest_private.csv", index=False)
    public_labels.to_csv(args.output_dir / "labels.csv", index=False)
    group_counts = {
        group: int(public_labels[column].sum()) for group, column in GROUP_COLUMNS.items()
    }
    split_counts = public_labels["split"].value_counts().sort_index().to_dict()
    summary = {
        "task": "exploratory_case_level_inhospital_lsi_group_classification",
        "not_valid_for": "future_lsi_prediction_or_time_localization",
        "input": {"channels": ["ECG2w", "PPGw"], "segment_count": args.segment_count,
                  "segment_samples": args.segment_samples, "sample_rate_hz": args.sample_rate_hz},
        "phase2_eligible_cases": int(demo["studyid"].nunique()),
        "cases_with_manifest_candidates": int(len(items)),
        "cases_with_usable_ecg2_ppg": int(len(public_labels)),
        "positive_cases": int(public_labels["any_inhospital_lsi"].sum()),
        "controls": int((public_labels["any_inhospital_lsi"] == 0).sum()),
        "groups": group_counts,
        "splits": {key: int(value) for key, value in split_counts.items()},
    }
    (args.output_dir / "cohort_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
