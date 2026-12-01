#!/usr/bin/env python3
"""Build a deterministic TRU-FM segment manifest without reading signal arrays."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
import time
from collections import Counter
from pathlib import Path

import h5py
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from trufm.config import load_config
from trufm.logging_utils import configure_logging
from trufm.mat_reader import MATLAB_DAY_SEC, channel_intervals
from trufm.sampling import select_segment_starts, stable_hash, stable_seed
from trufm.statistics import resolve_waveform_path

LOG = logging.getLogger("manifest")
FIELDS = [
    "segment_hash", "case_hash", "source_file_hash", "source_path", "year",
    "accountno", "start_matlab_datenum", "start_offset_sec", "end_offset_sec",
    "is_first_hour", "selection_rank", "minimum_spacing_sec", "required_channel",
    "available_interval_count", "sampling_rate_hz", "window_samples", "selection_seed",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/sampling_v01.yaml")
    parser.add_argument("--max-files", type=int, default=0, help="0 means all eligible files")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config, PROJECT_ROOT)
    configure_logging(PROJECT_ROOT / "logs", "build_manifest", args.verbose)
    out_dir = cfg["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "sampling_manifest_private.csv"
    summary_path = out_dir / "manifest_summary.json"
    df = pd.read_csv(cfg["metadata_csv"], dtype=str, keep_default_na=False)
    eligible = df[df["pretraining"].eq("1") & df["file_path"].str.strip().ne("")].copy()
    if (eligible["studyid"].str.strip() != "").any():
        raise RuntimeError("RITMO leakage invariant failed: eligible rows contain studyid")
    eligible = eligible.sort_values(["year", "accountno", "file_path"], kind="stable")
    if args.max_files > 0:
        eligible = eligible.head(args.max_files)
    completed: set[str] = set()
    write_header = True
    mode = "w"
    if args.resume and manifest_path.exists():
        with manifest_path.open(newline="", encoding="utf-8") as handle:
            completed = {row["case_hash"] for row in csv.DictReader(handle)}
        mode, write_header = "a", False
        LOG.info("Resume enabled: %d cases already represented", len(completed))
    elif manifest_path.exists():
        LOG.info("Replacing existing manifest: %s", manifest_path)

    started = time.perf_counter()
    counters: Counter[str] = Counter()
    segments = 0
    LOG.info("Dataset: %s", cfg["dataset_name"])
    LOG.info("Eligible files selected: %d | K=%ss | first-hour=%s%% | cap=%d", len(eligible), cfg["minimum_spacing_sec"], int(cfg["first_hour_fraction"] * 100), cfg["max_segments_per_file"])
    with manifest_path.open(mode, newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, lineterminator="\n")
        if write_header: writer.writeheader()
        for ordinal, (_, row) in enumerate(eligible.iterrows(), 1):
            source = resolve_waveform_path(row["file_path"], cfg["waveform_root"])
            case_key = f"{row['accountno']}|{row['file_path']}"
            case_hash = stable_hash("c", case_key)
            if case_hash in completed:
                counters["resume_skipped"] += 1; continue
            counters["files_attempted"] += 1
            if source is None or not source.is_file():
                counters["missing_file"] += 1; continue
            try:
                with h5py.File(source, "r") as h5:
                    intervals = channel_intervals(
                        h5, cfg["required_channel"],
                        cfg["window_samples"] / cfg["sample_rate_hz"],
                        cfg["sample_rate_hz"],
                    )
            except Exception as exc:
                counters["read_error"] += 1
                LOG.warning("Read failed | file=%s | error=%s", source, exc)
                continue
            if not intervals:
                counters["no_required_channel_coverage"] += 1; continue
            file_seed = stable_seed(cfg["seed"], case_key)
            starts = select_segment_starts(
                intervals, cfg["minimum_spacing_sec"], cfg["max_segments_per_file"],
                cfg["first_hour_sec"], cfg["first_hour_fraction"], file_seed,
            )
            for selected in starts:
                segment_key = f"{case_key}|{selected.start_mat:.12f}|{cfg['window_samples']}"
                writer.writerow({
                    "segment_hash": stable_hash("s", segment_key), "case_hash": case_hash,
                    "source_file_hash": stable_hash("f", row["file_path"]), "source_path": source,
                    "year": row["year"], "accountno": row["accountno"],
                    "start_matlab_datenum": f"{selected.start_mat:.12f}",
                    "start_offset_sec": f"{selected.offset_sec:.3f}",
                    "end_offset_sec": f"{selected.offset_sec + cfg['window_samples']/cfg['sample_rate_hz']:.3f}",
                    "is_first_hour": int(selected.is_first_hour), "selection_rank": selected.selection_rank,
                    "minimum_spacing_sec": cfg["minimum_spacing_sec"], "required_channel": cfg["required_channel"],
                    "available_interval_count": len(intervals), "sampling_rate_hz": cfg["sample_rate_hz"],
                    "window_samples": cfg["window_samples"], "selection_seed": file_seed,
                })
            segments += len(starts)
            counters["files_with_segments"] += bool(starts)
            counters["segments_first_hour"] += sum(s.is_first_hour for s in starts)
            counters["segments_later"] += sum(not s.is_first_hour for s in starts)
            if ordinal == 1 or ordinal % 100 == 0:
                LOG.info("Progress %d/%d | files_ok=%d | segments=%d | missing=%d | no_coverage=%d | errors=%d", ordinal, len(eligible), counters["files_with_segments"], segments, counters["missing_file"], counters["no_required_channel_coverage"], counters["read_error"])
            if ordinal % 100 == 0: handle.flush()
    elapsed = time.perf_counter() - started
    summary = {"dataset_name": cfg["dataset_name"], **dict(counters), "segments_written_this_run": segments, "elapsed_sec": round(elapsed, 3), "manifest": str(manifest_path)}
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    LOG.info("COMPLETE | files_ok=%d | segments=%d | first_hour=%d | later=%d | elapsed=%.1fs", counters["files_with_segments"], segments, counters["segments_first_hour"], counters["segments_later"], elapsed)
    LOG.info("Manifest: %s", manifest_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
