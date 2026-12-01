#!/usr/bin/env python3
"""Create a channel-subset RITMO cache while retaining an identical cohort.

This makes paired input-ablation experiments reproducible: labels, splits,
case hashes, and waveform time windows are copied unchanged; only the channel
axis of locally cached, normalized waveform arrays is selected.  It never
modifies a mounted source directory.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def set_process_title() -> None:
    """Keep this short local preprocessing job identifiable in monitors."""
    try:
        import setproctitle

        setproctitle.setproctitle("RLSI-2CH-CACHE")
    except ImportError:
        pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-cohort-dir", type=Path, required=True)
    parser.add_argument("--source-cache-dir", type=Path, required=True)
    parser.add_argument("--output-cohort-dir", type=Path, required=True)
    parser.add_argument("--channels", required=True, help="comma-separated ordered channel names")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    set_process_title()
    requested_channels = tuple(channel.strip() for channel in args.channels.split(",") if channel.strip())
    if not requested_channels:
        raise ValueError("--channels must name at least one channel")
    if args.output_cohort_dir.exists() and any(args.output_cohort_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"output exists and is non-empty: {args.output_cohort_dir}")

    manifest = pd.read_csv(args.source_cohort_dir / "case_manifest_private.csv")
    labels = pd.read_csv(args.source_cohort_dir / "labels.csv")
    source_channel_sets = manifest["channels"].drop_duplicates().tolist()
    if len(source_channel_sets) != 1:
        raise ValueError(f"expected one source channel order, found {source_channel_sets}")
    source_channels = tuple(source_channel_sets[0].split(","))
    absent = set(requested_channels).difference(source_channels)
    if absent:
        raise ValueError(f"requested channels missing from source cache: {sorted(absent)}")
    channel_indices = [source_channels.index(channel) for channel in requested_channels]

    args.output_cohort_dir.mkdir(parents=True, exist_ok=True)
    output_cache = args.output_cohort_dir / "waveform_cache"
    output_cache.mkdir(exist_ok=True)
    manifest = manifest.copy()
    manifest["channels"] = ",".join(requested_channels)
    manifest.to_csv(args.output_cohort_dir / "case_manifest_private.csv", index=False)
    labels.to_csv(args.output_cohort_dir / "labels.csv", index=False)

    written = 0
    bytes_written = 0
    for case_hash in manifest["case_hash"]:
        source = args.source_cache_dir / f"{case_hash}.npz"
        target = output_cache / source.name
        if not source.exists():
            raise FileNotFoundError(f"missing source cache entry: {source}")
        if target.exists() and not args.overwrite:
            continue
        with np.load(source) as archive:
            signals = archive["signals"]
        if signals.ndim != 3 or signals.shape[1] != len(source_channels):
            raise ValueError(f"unexpected cache shape for {source}: {signals.shape}")
        np.savez_compressed(target, signals=signals[:, channel_indices, :])
        written += 1
        bytes_written += target.stat().st_size

    source_summary = args.source_cohort_dir / "cohort_summary.json"
    if source_summary.exists():
        shutil.copy2(source_summary, args.output_cohort_dir / "source_cohort_summary.json")
    summary = {
        "source_cohort_dir": str(args.source_cohort_dir),
        "source_cache_dir": str(args.source_cache_dir),
        "source_channels": list(source_channels),
        "selected_channels": list(requested_channels),
        "channel_indices": channel_indices,
        "case_count": int(len(manifest)),
        "cache_entries_written": written,
        "bytes_written": bytes_written,
        "invariant": "case hashes, splits, labels, and windows are copied unchanged",
    }
    (args.output_cohort_dir / "channel_subset_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
