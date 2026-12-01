#!/usr/bin/env python3
"""Cache fixed-window ECG2+PPG inputs locally for RITMO group experiments.

The cache contains only normalized waveform arrays indexed by the existing
derived case hash. It does not alter the read-only RITMO or VScutTRU mounts.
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

from trufm.mat_reader import extract_channel


def set_process_title() -> None:
    """Make the long-running cache job identifiable in process monitors."""
    title = "RLSI-CACHE-w5m"
    try:
        import setproctitle

        setproctitle.setproctitle(title)
    except ImportError:
        pass
    print(f"process_title={title}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest", type=Path,
        default=PROJECT_ROOT / "data/processed/ritmo_lsi_group_v01/case_manifest_private.csv",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=PROJECT_ROOT / "data/processed/ritmo_lsi_group_v01/waveform_cache",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-cases", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def normalize(values: np.ndarray, max_missing_fraction: float = 0.20) -> tuple[np.ndarray, int] | None:
    """Repair limited NaN padding/gaps, then z-normalize one encoder segment."""
    values = np.asarray(values, dtype=np.float32).copy()
    missing = ~np.isfinite(values)
    if missing.mean() > max_missing_fraction or missing.all():
        return None
    if missing.any():
        positions = np.arange(values.size)
        values[missing] = np.interp(positions[missing], positions[~missing], values[~missing])
    mean = float(np.nanmean(values))
    std = float(np.nanstd(values))
    return ((values - mean) / (std if std > 1e-6 else 1.0)).astype(np.float32), int(missing.sum())


def cache_case(item: tuple[dict[str, object], str, bool]) -> dict[str, object]:
    row, output_dir_string, overwrite = item
    output = Path(output_dir_string) / f"{row['case_hash']}.npz"
    if output.exists() and not overwrite:
        return {"status": "skipped"}
    try:
        start = float(row["window_start_matlab_datenum"])
        samples = int(row["segment_samples"])
        rate = float(row["sample_rate_hz"])
        count = int(row["segment_count"])
        channels_to_read = tuple(str(row.get("channels", "ECG2w,PPGw")).split(","))
        segments = []
        imputed_samples = 0
        with h5py.File(str(row["waveform_path"]), "r") as handle:
            for index in range(count):
                segment_start = start + (index * samples / rate / 86400.0)
                channels = []
                for channel in channels_to_read:
                    values = extract_channel(handle, channel, segment_start, samples, rate)
                    if values is None or values.size != samples:
                        return {"status": "invalid"}
                    normalized = normalize(values)
                    if normalized is None:
                        return {"status": "invalid"}
                    signal, missing = normalized
                    imputed_samples += missing
                    channels.append(signal)
                segments.append(np.stack(channels, axis=0))
        np.savez_compressed(output, signals=np.stack(segments, axis=0))
        return {"status": "written", "bytes": output.stat().st_size, "imputed_samples": imputed_samples}
    except (OSError, ValueError):
        return {"status": "error"}


def main() -> int:
    set_process_title()
    args = parse_args()
    manifest = pd.read_csv(args.manifest)
    if args.max_cases:
        manifest = manifest.head(args.max_cases)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = manifest.to_dict("records")
    items = [(row, str(args.output_dir), args.overwrite) for row in rows]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(cache_case, items, chunksize=2))
    counts = pd.Series([row["status"] for row in results]).value_counts().to_dict()
    summary = {
        "source_manifest": str(args.manifest), "requested_cases": len(rows),
        "cache_dir": str(args.output_dir), "status_counts": {key: int(value) for key, value in counts.items()},
        "bytes_written": int(sum(int(row.get("bytes", 0)) for row in results)),
        "imputed_samples": int(sum(int(row.get("imputed_samples", 0)) for row in results)),
    }
    (args.output_dir / "cache_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
