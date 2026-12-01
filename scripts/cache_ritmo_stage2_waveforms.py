#!/usr/bin/env python3
"""Cache normalized Stage-2 waveform windows outside the read-only mount."""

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


def normalize(values: np.ndarray, max_missing_fraction: float = 0.20) -> tuple[np.ndarray, int] | None:
    values = np.asarray(values, dtype=np.float32).copy()
    missing = ~np.isfinite(values)
    if missing.all() or missing.mean() > max_missing_fraction:
        return None
    if missing.any():
        positions = np.arange(values.size)
        values[missing] = np.interp(positions[missing], positions[~missing], values[~missing])
    mean, std = float(values.mean()), float(values.std())
    return ((values - mean) / (std if std > 1e-6 else 1.0)).astype(np.float32), int(missing.sum())


def cache_case(item: tuple[list[dict[str, object]], str]) -> list[dict[str, object]]:
    """Cache every indexed window from one case with a single HDF5 open."""
    rows, output_string = item
    results: list[dict[str, object]] = []
    try:
        with h5py.File(str(rows[0]["waveform_path"]), "r") as handle:
            for row in rows:
                output = Path(output_string) / f"{row['window_hash']}.npz"
                if output.is_file():
                    results.append({"status": "skipped", "bytes": output.stat().st_size})
                    continue
                start = float(row["window_start_matlab_datenum"])
                samples, count = int(row["segment_samples"]), int(row["segment_count"])
                rate = float(row["sample_rate_hz"])
                channels = tuple(str(row["channels"]).split(","))
                pieces, imputed = [[] for _ in range(count)], 0
                valid = True
                for channel in channels:
                    full = extract_channel(handle, channel, start, count * samples, rate)
                    if full is None or full.size != count * samples:
                        valid = False
                        break
                    for index in range(count):
                        values = full[index * samples:(index + 1) * samples]
                        normalized = normalize(values)
                        if normalized is None:
                            valid = False
                            break
                        signal, missing = normalized
                        pieces[index].append(signal); imputed += missing
                    if not valid:
                        break
                if not valid:
                    results.append({"status": "invalid", "bytes": 0})
                    continue
                np.savez_compressed(output, signals=np.stack([np.stack(piece) for piece in pieces]))
                results.append({"status": "written", "bytes": output.stat().st_size, "imputed": imputed})
    except (OSError, ValueError):
        return [{"status": "error", "bytes": 0} for _ in rows]
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-windows", type=int, default=0)
    args = parser.parse_args()
    title = "lsi-s2@data@cache"
    try:
        import setproctitle
        setproctitle.setproctitle(title)
    except ImportError:
        pass
    print(f"Process title: {title}", flush=True)
    manifest = pd.read_csv(args.cohort_dir / "window_manifest_private.csv")
    if args.max_windows:
        manifest = manifest.head(args.max_windows)
    output = args.cohort_dir / "waveform_cache"; output.mkdir(parents=True, exist_ok=True)
    grouped = [frame.to_dict("records") for _, frame in manifest.groupby("case_hash", sort=False)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        nested = list(pool.map(cache_case, [(rows, str(output)) for rows in grouped], chunksize=1))
    results = [row for case_results in nested for row in case_results]
    counts = pd.Series([row["status"] for row in results]).value_counts().to_dict()
    summary = {"requested": len(manifest), "status_counts": {k: int(v) for k, v in counts.items()},
               "total_cached_bytes": int(sum(row["bytes"] for row in results)),
               "imputed_samples_written": int(sum(row.get("imputed", 0) for row in results))}
    (output / "cache_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
