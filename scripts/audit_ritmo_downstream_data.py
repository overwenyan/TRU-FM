#!/usr/bin/env python3
"""Audit RITMO metadata linkage and waveform coverage for LSI experiments.

Only aggregate, de-identified summaries are written. Raw waveform files are
opened read-only from the VScutTRU mount.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path, PureWindowsPath

import h5py
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from trufm.mat_reader import MATLAB_DAY_SEC, channel_intervals


CHANNELS = ("ECG1w", "ECG2w", "ECG3w", "PPGw", "AR1w")
DEFAULT_METADATA = PROJECT_ROOT / "data/metadata/trufilelist_exclude_ritmo_pretraining.csv"
DEFAULT_WAVEFORM_ROOT = Path("/home/gpu_worker7/VScutTRU/waveform")
DEFAULT_OUTPUT = PROJECT_ROOT / "data/metadata/ritmo_downstream_waveform_audit.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--waveform-root", type=Path, default=DEFAULT_WAVEFORM_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-files", type=int, default=0)
    return parser.parse_args()


def intersect_intervals(
    left: list[tuple[float, float]], right: list[tuple[float, float]]
) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    i = j = 0
    while i < len(left) and j < len(right):
        start = max(left[i][0], right[j][0])
        end = min(left[i][1], right[j][1])
        if end >= start:
            out.append((start, end))
        if left[i][1] <= right[j][1]:
            i += 1
        else:
            j += 1
    return out


def analyze_file(item: tuple[int, str]) -> dict:
    year, path_string = item
    result = {"year": int(year), "readable": False, **{ch: False for ch in CHANNELS}}
    result.update({
        "pair_total_hours": 0.0,
        "pair_max_contiguous_min": 0.0,
        "pair_span_hours": 0.0,
        "pair_30sec": False,
        "pair_5min": False,
        "pair_4hour": False,
    })
    try:
        with h5py.File(path_string, "r") as handle:
            intervals = {}
            for channel in CHANNELS:
                intervals[channel] = channel_intervals(handle, channel, window_sec=0.0)
                result[channel] = bool(intervals[channel])
            paired = intersect_intervals(intervals["ECG2w"], intervals["PPGw"])
            durations_sec = [(end - start) * MATLAB_DAY_SEC for start, end in paired]
            if paired:
                result["pair_total_hours"] = float(sum(durations_sec) / 3600.0)
                result["pair_max_contiguous_min"] = float(max(durations_sec) / 60.0)
                result["pair_span_hours"] = float((paired[-1][1] - paired[0][0]) * MATLAB_DAY_SEC / 3600.0)
                result["pair_30sec"] = max(durations_sec) >= 30.0
                result["pair_5min"] = max(durations_sec) >= 300.0
                result["pair_4hour"] = max(durations_sec) >= 4 * 3600.0
            result["readable"] = True
    except (OSError, ValueError):
        pass
    return result


def summarize(group: pd.DataFrame, label: str) -> dict:
    n = len(group)
    readable = group[group["readable"]]
    row = {"group": label, "n_cases": n, "readable_n": int(len(readable))}
    for channel in CHANNELS:
        count = int(readable[channel].sum())
        row[f"{channel}_n"] = count
        row[f"{channel}_pct"] = round(100 * count / len(readable), 2) if len(readable) else 0.0
    for field in ("pair_30sec", "pair_5min", "pair_4hour"):
        count = int(readable[field].sum())
        row[f"{field}_n"] = count
        row[f"{field}_pct"] = round(100 * count / len(readable), 2) if len(readable) else 0.0
    for field in ("pair_total_hours", "pair_max_contiguous_min", "pair_span_hours"):
        values = readable[field].to_numpy(dtype=float)
        row[f"{field}_median"] = round(float(np.median(values)), 3) if len(values) else 0.0
        row[f"{field}_p25"] = round(float(np.quantile(values, 0.25)), 3) if len(values) else 0.0
        row[f"{field}_p75"] = round(float(np.quantile(values, 0.75)), 3) if len(values) else 0.0
    return row


def main() -> int:
    args = parse_args()
    metadata = pd.read_csv(args.metadata)
    ritmo = metadata[metadata["studyid"].notna()].copy()
    linked = ritmo[ritmo["file_path"].notna() & ritmo["year"].notna()].copy()
    linked["resolved_path"] = [
        str(args.waveform_root / str(int(year)) / PureWindowsPath(str(path)).name)
        for year, path in zip(linked["year"], linked["file_path"])
    ]
    if args.max_files > 0:
        linked = linked.head(args.max_files)
    items = [(int(year), path) for year, path in zip(linked["year"], linked["resolved_path"])]

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(analyze_file, items, chunksize=16))
    detail = pd.DataFrame(results)

    rows = [summarize(detail, "overall_linked")]
    rows.extend(summarize(group, str(int(year))) for year, group in detail.groupby("year", sort=True))
    summary = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output, index=False)

    metadata_summary = {
        "ritmo_cases": int(len(ritmo)),
        "unique_studyids": int(ritmo["studyid"].nunique()),
        "waveform_filename_present": int(ritmo["file_path"].notna().sum()),
        "registry_match_present": int(ritmo["Study_no"].notna().sum()),
        "waveforms_audited": int(len(detail)),
        "waveforms_readable": int(detail["readable"].sum()),
        "lsi_name_columns": [],
        "lsi_timestamp_columns": [],
        "hospital_admission_timestamp_columns": [],
    }
    args.output.with_suffix(".json").write_text(json.dumps(metadata_summary, indent=2) + "\n")
    print(json.dumps(metadata_summary, indent=2))
    print("\n" + summary.to_string(index=False))
    print(f"\nWrote {args.output} and {args.output.with_suffix('.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
