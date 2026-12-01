#!/usr/bin/env python3
"""Extract waveform arrays for a frozen TRU-FM sampling manifest."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections import Counter
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from trufm.config import load_config
from trufm.logging_utils import configure_logging
from trufm.mat_reader import extract_channel

LOG = logging.getLogger("extract")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/sampling_v01.yaml")
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--max-segments", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def valid_signal(array: np.ndarray | None, max_nan: float, flat_std: float) -> tuple[bool, str]:
    if array is None or array.size == 0: return False, "missing"
    finite = np.isfinite(array)
    if 1.0 - finite.mean() > max_nan: return False, "too_many_nonfinite"
    if finite.sum() < 2 or float(np.nanstd(array)) < flat_std: return False, "flat"
    return True, "ok"


def schema(channels: list[str], window_samples: int) -> pa.Schema:
    fields = [
        pa.field("segment_hash", pa.string()), pa.field("case_hash", pa.string()),
        pa.field("source_file_hash", pa.string()), pa.field("year", pa.int16()),
        pa.field("start_offset_sec", pa.float32()), pa.field("is_first_hour", pa.bool_()),
        pa.field("channel_mask", pa.list_(pa.bool_(), len(channels))),
        pa.field("quality_flags", pa.string()),
    ]
    # Variable-length list storage permits null optional channels. Every present
    # waveform is still validated to exactly window_samples before serialization.
    fields += [pa.field(ch, pa.list_(pa.float32()), nullable=True) for ch in channels]
    return pa.schema(fields)


def main() -> int:
    args = parse_args(); cfg = load_config(args.config, PROJECT_ROOT)
    configure_logging(PROJECT_ROOT / "logs", "extract_segments", args.verbose)
    out_dir = cfg["output_dir"]; parquet_dir = out_dir / "parquet"; parquet_dir.mkdir(parents=True, exist_ok=True)
    manifest = args.manifest or out_dir / "sampling_manifest_private.csv"
    rows = pd.read_csv(manifest, dtype={"segment_hash": str, "case_hash": str, "source_path": str})
    if args.max_segments > 0: rows = rows.head(args.max_segments)
    existing = sorted(parquet_dir.glob("part-*.parquet"))
    completed: set[str] = set()
    if args.resume:
        for path in existing:
            completed.update(pq.read_table(path, columns=["segment_hash"])["segment_hash"].to_pylist())
        LOG.info("Resume enabled: %d existing segments", len(completed))
    elif existing:
        raise RuntimeError(f"Output contains {len(existing)} shards; use --resume or choose an empty output")
    rows = rows[~rows["segment_hash"].isin(completed)]
    part_index = len(existing); buffer: list[dict] = []; counters: Counter[str] = Counter(); started = time.perf_counter()
    output_schema = schema(cfg["channels"], cfg["window_samples"])

    def flush() -> None:
        nonlocal part_index, buffer
        if not buffer: return
        path = parquet_dir / f"part-{part_index:05d}.parquet"
        pq.write_table(pa.Table.from_pylist(buffer, schema=output_schema), path, compression=cfg["compression"])
        LOG.info("Wrote shard %s | rows=%d | size=%.2f MiB", path.name, len(buffer), path.stat().st_size / 2**20)
        part_index += 1; buffer = []

    LOG.info("Dataset: %s | pending segments=%d | channels=%s", cfg["dataset_name"], len(rows), ",".join(cfg["channels"]))
    ordinal = 0
    for source_path, file_rows in rows.groupby("source_path", sort=False):
        try:
            with h5py.File(source_path, "r") as h5:
              for row in file_rows.itertuples(index=False):
                ordinal += 1
                arrays: dict[str, list[float] | None] = {}; mask: list[bool] = []; flags = []
                for channel in cfg["channels"]:
                    array = extract_channel(h5, channel, float(row.start_matlab_datenum), cfg["window_samples"], cfg["sample_rate_hz"])
                    ok, reason = valid_signal(array, cfg["max_nan_fraction"], cfg["flat_std_threshold"])
                    mask.append(ok)
                    arrays[channel] = array.tolist() if ok else None
                    if not ok: flags.append(f"{channel}:{reason}")
                required_idx = cfg["channels"].index(cfg["required_channel"])
                if not mask[required_idx]:
                    counters["required_channel_qc_failed"] += 1; continue
                buffer.append({
                    "segment_hash": row.segment_hash, "case_hash": row.case_hash,
                    "source_file_hash": row.source_file_hash, "year": int(row.year),
                    "start_offset_sec": float(row.start_offset_sec), "is_first_hour": bool(row.is_first_hour),
                    "channel_mask": mask, "quality_flags": ";".join(flags), **arrays,
                })
                counters["segments_written"] += 1
                for channel, present in zip(cfg["channels"], mask): counters[f"channel_{channel}_valid"] += present
                if len(buffer) >= cfg["parquet_rows_per_shard"]: flush()
        except Exception as exc:
            failed = len(file_rows)
            counters["read_error"] += failed; ordinal += failed
            LOG.warning("Read failed | file=%s | segments=%d | error=%s", source_path, failed, exc)
        if ordinal == len(file_rows) or ordinal % 100 == 0 or ordinal == len(rows):
            LOG.info("Progress %d/%d | accepted=%d | required_qc_fail=%d | read_errors=%d", ordinal, len(rows), counters["segments_written"], counters["required_channel_qc_failed"], counters["read_error"])
    flush()
    elapsed = time.perf_counter() - started
    summary = {"dataset_name": cfg["dataset_name"], **dict(counters), "segments_requested": len(rows), "elapsed_sec": round(elapsed, 3), "parquet_shards_total": len(list(parquet_dir.glob('part-*.parquet')))}
    (out_dir / "extraction_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    LOG.info("COMPLETE | accepted=%d/%d | QC failures=%d | read errors=%d | elapsed=%.1fs", counters["segments_written"], len(rows), counters["required_channel_qc_failed"], counters["read_error"], elapsed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
