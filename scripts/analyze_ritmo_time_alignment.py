#!/usr/bin/env python3
"""Aggregate-only test of RITMO clinical-to-waveform timestamp alignment.

The script does not write to mounted data and intentionally never prints study
identifiers. It tests the limited hypothesis that clinical timestamps retain
their time-of-day and differ from MATLAB waveform timestamps by an integral,
study-specific number of days.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from trufm.mat_reader import MATLAB_DAY_SEC, channel_intervals
from trufm.statistics import resolve_waveform_path

METADATA_PATH = PROJECT_ROOT / "data/metadata/trufilelist_exclude_ritmo_pretraining.csv"
WAVEFORM_ROOT = Path("/home/gpu_worker7/VScutTRU")
LSI_PATH = Path("/home/gpu_worker7/RITMO/RITMO Phase 2 Delivery Copy/database tables/LSI.csv")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--max-studies", type=int, default=0, help="0 means all linked studies")
    parser.add_argument("--seed", type=int, default=42, help="Random-sample seed when --max-studies is set")
    return parser.parse_args()


def datetime_to_matlab_datenum(value: pd.Timestamp) -> float:
    value = pd.Timestamp(value).to_pydatetime()
    midnight = value.replace(hour=0, minute=0, second=0, microsecond=0)
    return value.toordinal() + 366 + (value - midnight).total_seconds() / MATLAB_DAY_SEC


def intersect_intervals(left: list[tuple[float, float]], right: list[tuple[float, float]]) -> list[tuple[float, float]]:
    result: list[tuple[float, float]] = []
    i = j = 0
    while i < len(left) and j < len(right):
        start, end = max(left[i][0], right[j][0]), min(left[i][1], right[j][1])
        if start <= end:
            result.append((start, end))
        if left[i][1] <= right[j][1]:
            i += 1
        else:
            j += 1
    return result


def read_paired_coverage(path: Path) -> list[tuple[float, float]]:
    with h5py.File(path, "r") as handle:
        return intersect_intervals(
            channel_intervals(handle, "ECG2w", window_sec=0.0),
            channel_intervals(handle, "PPGw", window_sec=0.0),
        )


def candidate_day_shifts(event_time: float, intervals: list[tuple[float, float]]) -> set[int]:
    """Integer date shifts that place one clinical event inside waveform coverage."""
    shifts: set[int] = set()
    epsilon_days = 0.5 / MATLAB_DAY_SEC
    for start, end in intervals:
        lower = math.ceil(start - event_time - epsilon_days)
        upper = math.floor(end - event_time + epsilon_days)
        shifts.update(range(lower, upper + 1))
    return shifts


def analyze_study(item: tuple[str, list[str], list[float]]) -> dict[str, int | float | bool]:
    _, paths, event_times = item
    intervals: list[tuple[float, float]] = []
    for path_string in paths:
        try:
            intervals.extend(read_paired_coverage(Path(path_string)))
        except (OSError, ValueError):
            continue
    if not intervals:
        return {"readable": False, "events": len(event_times), "events_with_candidate": 0, "best_shift_support": 0, "unique_best_shift": False}

    support: Counter[int] = Counter()
    event_candidate_count = 0
    for event_time in event_times:
        shifts = candidate_day_shifts(event_time, intervals)
        if shifts:
            event_candidate_count += 1
            support.update(shifts)

    best = max(support.values(), default=0)
    unique_best = best > 0 and sum(value == best for value in support.values()) == 1
    duration_hours = sum(end - start for start, end in intervals) * 24.0
    return {
        "readable": True,
        "events": len(event_times),
        "events_with_candidate": event_candidate_count,
        "best_shift_support": best,
        "unique_best_shift": unique_best,
        "paired_hours": duration_hours,
    }


def main() -> int:
    args = parse_args()
    metadata = pd.read_csv(METADATA_PATH, dtype=str, keep_default_na=False)
    metadata = metadata[metadata["studyid"].ne("") & metadata["file_path"].ne("")].copy()
    metadata["waveform_path"] = metadata["file_path"].map(lambda value: resolve_waveform_path(value, WAVEFORM_ROOT))
    metadata = metadata[metadata["waveform_path"].map(Path.is_file)]

    labels = pd.read_csv(LSI_PATH, dtype=str, keep_default_na=False)
    labels["timestamp"] = pd.to_datetime(labels["timestamp"], errors="coerce")
    labels["in_hospital"] = pd.to_numeric(labels["In_hospital"], errors="coerce").fillna(0).astype(int)
    labels = labels[labels["in_hospital"].eq(1) & labels["timestamp"].notna()].copy()
    labels["event_time"] = labels["timestamp"].map(datetime_to_matlab_datenum)

    paths_by_study = metadata.groupby("studyid")["waveform_path"].agg(lambda paths: [str(path) for path in dict.fromkeys(paths)])
    events_by_study = labels.groupby("studyid")["event_time"].agg(list)
    common = sorted(set(paths_by_study.index) & set(events_by_study.index))
    if args.max_studies:
        rng = np.random.default_rng(args.seed)
        common = sorted(rng.choice(common, size=min(args.max_studies, len(common)), replace=False).tolist())
    items = [(studyid, paths_by_study.loc[studyid], events_by_study.loc[studyid]) for studyid in common]

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(analyze_study, items))

    readable = [row for row in results if row["readable"]]
    summary = {
        "linked_studies_examined": len(results),
        "paired_waveform_readable_studies": len(readable),
        "in_hospital_lsi_events": int(sum(row["events"] for row in results)),
        "events_with_at_least_one_integer_day_candidate": int(sum(row["events_with_candidate"] for row in results)),
        "studies_with_any_candidate": int(sum(row["events_with_candidate"] > 0 for row in results)),
        "studies_with_unique_best_shift": int(sum(bool(row["unique_best_shift"]) for row in results)),
        "studies_best_shift_support_ge_2": int(sum(row["best_shift_support"] >= 2 for row in results)),
        "paired_coverage_hours_median": round(float(np.median([row["paired_hours"] for row in readable])), 3) if readable else 0.0,
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
