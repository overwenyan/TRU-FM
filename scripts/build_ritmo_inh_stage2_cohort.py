#!/usr/bin/env python3
"""Build the in-hospital RITMO Stage-2 continuous-alert cohort.

Prediction time ``t`` is elapsed time from hospital admission.  Each example
uses ``[t-30 s, t]`` and predicts an LSI in ``(t, t+15 min]``.  The first two
prediction times (30 and 60 seconds) and then five-minute times are retained
for evaluation/training.  A label is ineligible when the same LSI occurred in
``(t-15 min, t]``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from trufm.mat_reader import channel_intervals
from trufm.ritmo import Stage2Config, stage2_evaluation_times
from trufm.ritmo_lsi_groups import GROUP_COLUMNS, LSI_GROUPS, in_hospital_mask

DEFAULT_RITMO = Path("/home/gpu_worker7/RITMO/RITMO Phase 2 Delivery Copy")
MATLAB_TO_UNIX_DAYS = 719529


def set_process_title() -> str:
    title = "lsi-s2@data@index"
    try:
        import setproctitle
        setproctitle.setproctitle(title)
    except ImportError:
        pass
    return title


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ritmo-root", type=Path, default=DEFAULT_RITMO)
    parser.add_argument(
        "--source-manifest", type=Path,
        default=PROJECT_ROOT / "data/processed/ritmo_inh_stage1_4ch_imputed_v01/case_manifest_private.csv",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=PROJECT_ROOT / "data/processed/ritmo_inh_stage2_4ch_eval_v01",
    )
    parser.add_argument("--channels", default="ECG1w,ECG2w,ECG3w,PPGw")
    parser.add_argument("--segment-samples", type=int, default=1024)
    parser.add_argument("--sample-rate-hz", type=float, default=240.0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-cases", type=int, default=0)
    return parser.parse_args()


def intersect_intervals(interval_sets: list[list[tuple[float, float]]]) -> list[tuple[float, float]]:
    common = interval_sets[0]
    for intervals in interval_sets[1:]:
        overlap: list[tuple[float, float]] = []
        for left_start, left_end in common:
            for right_start, right_end in intervals:
                start, end = max(left_start, right_start), min(left_end, right_end)
                if end >= start:
                    overlap.append((start, end))
        common = overlap
        if not common:
            break
    return common


def inspect_case(item: tuple[dict[str, object], pd.Timestamp, tuple[str, ...], float]) -> list[dict[str, object]]:
    row, arrival, channels, input_seconds = item
    try:
        with h5py.File(str(row["waveform_path"]), "r") as handle:
            sets = [channel_intervals(handle, channel, window_sec=input_seconds) for channel in channels]
        common = intersect_intervals(sets) if all(sets) else []
        if not common:
            return []
        arrival_mat = arrival.timestamp() / 86400.0 + MATLAB_TO_UNIX_DAYS
        latest_end_seconds = max((end - arrival_mat) * 86400.0 + input_seconds for _, end in common)
        rows: list[dict[str, object]] = []
        for t in stage2_evaluation_times(latest_end_seconds):
            start = arrival_mat + (float(t) - input_seconds) / 86400.0
            if not any(left - 1e-10 <= start <= right + 1e-10 for left, right in common):
                continue
            key = f"{row['case_hash']}:{float(t):.3f}"
            rows.append({
                "window_hash": hashlib.sha256(key.encode()).hexdigest(),
                "case_hash": row["case_hash"], "split": row["split"],
                "waveform_path": row["waveform_path"],
                "window_start_matlab_datenum": start,
                "prediction_time_seconds": float(t),
            })
        return rows
    except (OSError, ValueError):
        return []


def time_stratum(t: float) -> str:
    if t < 30 * 60:
        return "0_30m"
    if t < 60 * 60:
        return "30_60m"
    if t < 2 * 60 * 60:
        return "1_2h"
    return "2_4h"


def main() -> int:
    args = parse_args()
    print(f"Process title: {set_process_title()}", flush=True)
    channels = tuple(part.strip() for part in args.channels.split(",") if part.strip())
    config = Stage2Config()
    segment_count = config.encoder_segments
    encoded_seconds = segment_count * args.segment_samples / args.sample_rate_hz
    if not channels or len(set(channels)) != len(channels):
        raise ValueError("--channels must be unique and non-empty")
    if args.workers < 1 or args.sample_rate_hz <= 0 or args.segment_samples < 1:
        raise ValueError("worker and signal parameters must be positive")

    source = pd.read_csv(args.source_manifest)
    source["studyid"] = source.waveform_path.map(lambda value: Path(value).stem)
    if args.max_cases:
        source = source.head(args.max_cases)
    tables = args.ritmo_root / "database tables"
    demo = pd.read_csv(tables / "demo_scores.csv", usecols=["studyid", "HOSPITALARRIVALTIME"])
    demo["arrival"] = pd.to_datetime(demo.HOSPITALARRIVALTIME, errors="coerce")
    source = source.merge(demo[["studyid", "arrival"]], on="studyid", how="inner", validate="one_to_one")
    source = source.dropna(subset=["arrival"])
    items = [(row, row["arrival"], channels, config.input_seconds) for row in source.to_dict("records")]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        nested = list(pool.map(inspect_case, items, chunksize=4))
    windows = pd.DataFrame([row for rows in nested for row in rows])
    if windows.empty:
        raise RuntimeError("no complete Stage-2 waveform windows found")
    windows["time_stratum"] = windows.prediction_time_seconds.map(time_stratum)
    windows["segment_count"] = segment_count
    windows["segment_samples"] = args.segment_samples
    windows["sample_rate_hz"] = args.sample_rate_hz
    windows["channels"] = ",".join(channels)

    clinical = source[["studyid", "case_hash", "arrival"]]
    targets = windows[["window_hash", "case_hash", "split", "prediction_time_seconds", "time_stratum"]].merge(
        clinical, on="case_hash", how="left", validate="many_to_one"
    )
    lsi = pd.read_csv(tables / "LSI.csv")
    lsi = lsi.loc[in_hospital_mask(lsi.In_hospital)].copy()
    lsi["lsi_group"] = lsi.lsi_group.astype(str).str.strip()
    lsi["event_time"] = pd.to_datetime(lsi.timestamp, errors="coerce")
    lsi = lsi.dropna(subset=["event_time"])
    events = {key: frame for key, frame in lsi.groupby("studyid")}
    occurrence = {column: [] for column in GROUP_COLUMNS.values()}
    eligibility = {f"eligible_{column.removeprefix('label_')}": [] for column in GROUP_COLUMNS.values()}
    for row in targets.itertuples(index=False):
        frame = events.get(row.studyid)
        t_abs = row.arrival + pd.to_timedelta(row.prediction_time_seconds, unit="s")
        future_end = t_abs + pd.to_timedelta(config.prediction_seconds, unit="s")
        history_start = t_abs - pd.to_timedelta(config.exclusion_lookback_seconds, unit="s")
        for group in LSI_GROUPS:
            column = GROUP_COLUMNS[group]
            if frame is None:
                future = recent = False
            else:
                group_times = frame.loc[frame.lsi_group.eq(group), "event_time"]
                future = bool(((group_times > t_abs) & (group_times <= future_end)).any())
                recent = bool(((group_times > history_start) & (group_times <= t_abs)).any())
            occurrence[column].append(int(future))
            eligibility[f"eligible_{column.removeprefix('label_')}"] .append(int(not recent))
    for column, values in occurrence.items():
        targets[column] = values
    for column, values in eligibility.items():
        targets[column] = values
    targets = targets.drop(columns=["studyid", "arrival"])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    windows.to_csv(args.output_dir / "window_manifest_private.csv", index=False)
    targets.to_csv(args.output_dir / "targets.csv", index=False)
    label_columns = list(GROUP_COLUMNS.values())
    eligible_columns = [f"eligible_{column.removeprefix('label_')}" for column in label_columns]
    summary = {
        "task": "in_hospital_stage2_continuous_alert_development",
        "definition": {"input": "[t-30s,t]", "target": "(t,t+15min]", "exclusion": "same LSI in (t-15min,t]"},
        "evaluation_schedule": "first two admission-anchored windows, then every five minutes",
        "input": {"channels": list(channels), "segments": segment_count, "encoded_seconds": encoded_seconds},
        "cases": int(windows.case_hash.nunique()), "windows": int(len(windows)),
        "splits": {key: int(value) for key, value in windows.split.value_counts().sort_index().items()},
        "strata": {key: int(value) for key, value in windows.time_stratum.value_counts().sort_index().items()},
        "eligible_positives": {
            label: int((targets[label].astype(bool) & targets[eligible].astype(bool)).sum())
            for label, eligible in zip(label_columns, eligible_columns)
        },
    }
    (args.output_dir / "cohort_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
