#!/usr/bin/env python3
"""Build time-aligned, fixed-window in-hospital ECG2+PPG LSI targets.

The input is the earliest continuous 70-segment ECG2+PPG window in each
RITMO cleaned in-hospital waveform file.  Labels are in-hospital LSI groups
strictly after the input and through four hours after the input start.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from trufm.mat_reader import extract_channel, channel_intervals
from trufm.ritmo_lsi_groups import (
    GROUP_COLUMNS,
    build_fixed_window_future_labels,
    stable_case_hash,
    stratified_case_splits,
)

DEFAULT_RITMO = Path("/home/gpu_worker7/RITMO/RITMO Phase 2 Delivery Copy")
MATLAB_TO_UNIX_DAYS = 719529


def set_process_title() -> None:
    title = "RINH-S1-COHORT"
    try:
        import setproctitle

        setproctitle.setproctitle(title)
    except ImportError:
        pass
    print(f"process_title={title}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ritmo-root", type=Path, default=DEFAULT_RITMO)
    parser.add_argument(
        "--output-dir", type=Path,
        default=PROJECT_ROOT / "data/processed/ritmo_inh_stage1_v01",
    )
    parser.add_argument("--segment-count", type=int, default=70)
    parser.add_argument("--channels", default="ECG1w,ECG2w,ECG3w,PPGw")
    parser.add_argument("--segment-samples", type=int, default=1024)
    parser.add_argument("--sample-rate-hz", type=float, default=240.0)
    parser.add_argument("--horizon-hours", type=float, default=4.0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-cases", type=int, default=0, help="smoke-test limit")
    return parser.parse_args()


def intersect_intervals(interval_sets: list[list[tuple[float, float]]]) -> list[tuple[float, float]]:
    """Return intervals common to every channel's valid coverage."""
    common = interval_sets[0]
    for intervals in interval_sets[1:]:
        result = []
        for left_start, left_end in common:
            for right_start, right_end in intervals:
                start, end = max(left_start, right_start), min(left_end, right_end)
                if end >= start:
                    result.append((start, end))
        common = result
        if not common:
            break
    return common


def first_paired_window(item: tuple[str, str, float, int, float, tuple[str, ...]]) -> dict[str, object]:
    studyid, path, input_seconds, window_samples, sample_rate_hz, channels = item
    try:
        with h5py.File(path, "r") as handle:
            intervals = [channel_intervals(handle, channel, window_sec=input_seconds) for channel in channels]
        common = intersect_intervals(intervals) if all(intervals) else []
        # Cleaning may leave NaN padding in the first packet despite continuous
        # timestamps.  Advance in packet-sized (two-second) steps to find the
        # earliest complete, finite input rather than imputing physiology.
        packet_days = 2.0 / 86400.0
        for interval_start, latest_start in common:
            # Five candidates cover the first eight seconds.  This handles the
            # leading-padding defect seen in cleaned files without repeatedly
            # streaming the same five-minute recording from the network mount.
            for attempt in range(5):
                start = interval_start + attempt * packet_days
                if start > latest_start:
                    break
                with h5py.File(path, "r") as handle:
                    values = [
                        extract_channel(handle, channel, start, window_samples, sample_rate_hz)
                        for channel in channels
                    ]
                if all(value is not None and np.all(np.isfinite(value)) for value in values):
                    return {"studyid": studyid, "waveform_path": path, "window_start_matlab_datenum": start}
    except OSError:
        pass
    return {"studyid": studyid}


def main() -> int:
    set_process_title()
    args = parse_args()
    if min(args.segment_count, args.segment_samples, args.workers) < 1 or args.sample_rate_hz <= 0:
        raise ValueError("segment parameters, workers, and sample rate must be positive")
    input_seconds = args.segment_count * args.segment_samples / args.sample_rate_hz
    channels = tuple(channel.strip() for channel in args.channels.split(",") if channel.strip())
    if not channels or len(set(channels)) != len(channels):
        raise ValueError("--channels must be a non-empty, comma-separated unique list")
    if input_seconds > 5 * 60:
        raise ValueError("fixed-window input must not exceed five minutes")
    waveform_dir = args.ritmo_root / "vs/cleaned/inH/waveform"
    tables_dir = args.ritmo_root / "database tables"
    paths = sorted(waveform_dir.glob("P2_*.mat"))
    if args.max_cases:
        paths = paths[:args.max_cases]
    window_samples = args.segment_count * args.segment_samples
    items = [
        (path.stem, str(path), input_seconds, window_samples, args.sample_rate_hz, channels)
        for path in paths
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        coverage = pd.DataFrame(pool.map(first_paired_window, items, chunksize=4))
    coverage = coverage.dropna(subset=["waveform_path", "window_start_matlab_datenum"]).copy()
    coverage["case_hash"] = coverage["studyid"].map(stable_case_hash)
    coverage["input_start"] = pd.to_datetime(
        coverage["window_start_matlab_datenum"] - MATLAB_TO_UNIX_DAYS, unit="D"
    )
    coverage["input_end"] = coverage["input_start"] + pd.to_timedelta(input_seconds, unit="s")
    lsi = pd.read_csv(tables_dir / "LSI.csv")
    labels = build_fixed_window_future_labels(
        coverage, lsi, prediction_horizon_seconds=args.horizon_hours * 60 * 60
    )
    labels["split"] = stratified_case_splits(labels, seed=args.seed)
    manifest = coverage.merge(labels[["case_hash", "split"]], on="case_hash", validate="one_to_one")
    manifest = manifest[["case_hash", "split", "waveform_path", "window_start_matlab_datenum"]].copy()
    manifest["segment_count"] = args.segment_count
    manifest["segment_samples"] = args.segment_samples
    manifest["sample_rate_hz"] = args.sample_rate_hz
    manifest["channels"] = ",".join(channels)
    public_labels = labels[[
        "case_hash", "split", "any_future_inhospital_lsi", "future_inhospital_lsi_event_count", *GROUP_COLUMNS.values()
    ]]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(args.output_dir / "case_manifest_private.csv", index=False)
    public_labels.to_csv(args.output_dir / "labels.csv", index=False)
    summary = {
        "task": "experimental_inhospital_fixed_window_future_lsi_group_prediction",
        "input": {"channels": list(channels), "seconds": input_seconds, "segments": args.segment_count},
        "target": {"interval": "(input_end, input_start + 4h]", "lsi_filter": "In_hospital == 1"},
        "files_scanned": len(paths), "usable_multichannel_cases": len(manifest),
        "future_positive_cases": int(public_labels["any_future_inhospital_lsi"].sum()),
        "groups": {group: int(public_labels[column].sum()) for group, column in GROUP_COLUMNS.items()},
        "splits": {key: int(value) for key, value in public_labels["split"].value_counts().sort_index().items()},
    }
    (args.output_dir / "cohort_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
