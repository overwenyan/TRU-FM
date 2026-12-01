#!/usr/bin/env python3
"""Audit admission anchors and build 15-minute timing targets for legacy LSI groups.

This is an in-hospital Stage-1 development target. The official five groups
still require an authoritative mapping from the delivered LSI descriptions.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from trufm.ritmo_lsi_groups import GROUP_COLUMNS, in_hospital_mask


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort-dir", type=Path, required=True)
    parser.add_argument("--ritmo-root", type=Path,
                        default=Path("/home/gpu_worker7/RITMO/RITMO Phase 2 Delivery Copy"))
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest = pd.read_csv(args.cohort_dir / "case_manifest_private.csv")
    labels = pd.read_csv(args.cohort_dir / "labels.csv")
    if set(manifest.case_hash) != set(labels.case_hash):
        raise ValueError("manifest and labels have different cases")
    cases = manifest[["case_hash", "split", "waveform_path", "window_start_matlab_datenum",
                      "segment_count", "segment_samples", "sample_rate_hz"]].copy()
    cases["studyid"] = cases.waveform_path.map(lambda path: Path(path).stem)
    cases["input_start"] = pd.to_datetime(cases.window_start_matlab_datenum - 719529, unit="D")
    cases["input_end"] = cases.input_start + pd.to_timedelta(
        cases.segment_count * cases.segment_samples / cases.sample_rate_hz, unit="s"
    )
    table_dir = args.ritmo_root / "database tables"
    demo = pd.read_csv(table_dir / "demo_scores.csv", encoding="latin1",
                       usecols=["studyid", "HOSPITALARRIVALTIME"])
    demo["arrival"] = pd.to_datetime(demo.HOSPITALARRIVALTIME, errors="coerce")
    cases = cases.merge(demo[["studyid", "arrival"]], on="studyid", how="left", validate="one_to_one")
    if cases.arrival.isna().any():
        raise ValueError("missing hospital arrival timestamp in cohort")
    cases["horizon_end"] = cases.arrival + pd.to_timedelta(4, unit="h")
    if (cases.input_end >= cases.horizon_end).any():
        raise ValueError("input window ends after the four-hour admission horizon")

    events = pd.read_csv(table_dir / "LSI.csv", encoding="latin1")
    events = events.loc[in_hospital_mask(events.In_hospital)].copy()
    events["lsi_group"] = events.lsi_group.astype(str).str.strip()
    events["event_time"] = pd.to_datetime(events.timestamp, errors="coerce")
    events = events[events.lsi_group.isin(GROUP_COLUMNS)].dropna(subset=["event_time"])
    future = events.merge(cases[["studyid", "case_hash", "input_end", "horizon_end"]],
                          on="studyid", how="inner")
    future = future[(future.event_time > future.input_end)
                    & (future.event_time <= future.horizon_end)].copy()
    # Bin 0 is (input_end, input_end + 15 min], with boundary events assigned
    # to the preceding bin. For late inputs, the final bin ends at arrival+4h.
    minutes = (future.event_time - future.input_end).dt.total_seconds() / 60
    future["bin"] = np.ceil(minutes / 15).astype(int) - 1
    if not future["bin"].between(0, 15).all():
        raise ValueError("event timing bin exceeds the 16-bin output")
    first = future.sort_values("event_time").drop_duplicates(["case_hash", "lsi_group"])
    targets = cases[["case_hash", "split"]].copy()
    for group, label_column in GROUP_COLUMNS.items():
        lookup = first.loc[first.lsi_group.eq(group)].set_index("case_hash")["bin"]
        targets[label_column] = targets.case_hash.isin(lookup.index).astype("int8")
        targets["bin_" + label_column.removeprefix("label_")] = (
            targets.case_hash.map(lookup).fillna(-1).astype("int8")
        )
    existing = labels.set_index("case_hash")[list(GROUP_COLUMNS.values())].sort_index()
    revised = targets.set_index("case_hash")[list(GROUP_COLUMNS.values())].sort_index()
    changed = int((existing != revised).any(axis=1).sum())
    delta = (cases.input_start - cases.arrival).dt.total_seconds() / 60
    summary = {
        "task": "in_hospital_stage1_development_10_legacy_groups",
        "cohort_cases": len(cases), "cases_with_arrival": int(cases.arrival.notna().sum()),
        "input_before_arrival_cases": int((delta < 0).sum()),
        "input_more_than_15_minutes_after_arrival_cases": int((delta > 15).sum()),
        "input_more_than_60_minutes_after_arrival_cases": int((delta > 60).sum()),
        "input_start_minutes_after_arrival_quantiles": {
            str(q): float(delta.quantile(q)) for q in [0, .05, .5, .95, 1]
        },
        "target_interval": "(input_end, hospital_arrival + 4 hours]",
        "timing_bins": "16 bins of 15 minutes after input_end, final bin truncated by horizon",
        "future_events": len(future), "future_positive_cases": int(future.case_hash.nunique()),
        "group_positive_cases": {group: int(targets[column].sum()) for group, column in GROUP_COLUMNS.items()},
        "cases_with_occurrence_changed_from_prior_horizon": changed,
        "official_five_group_mapping": "pending authoritative LSI description dictionary",
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    targets.to_csv(args.output_dir / "labels_with_timing.csv", index=False)
    (args.output_dir / "audit_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
