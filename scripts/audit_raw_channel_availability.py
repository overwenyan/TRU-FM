#!/usr/bin/env python3
"""Compare raw-MAT and extracted-Parquet channel availability by calendar year.

Raw availability is assessed at the source-file level: a channel is counted
when it has at least one non-empty waveform block.  Extracted availability is
assessed at the segment level from the frozen Parquet ``channel_mask``.  These
definitions intentionally differ: a channel can exist somewhere in a MAT file
but be absent or fail QC at a particular sampled segment.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

CHANNELS = ("ECG1w", "ECG2w", "ECG3w", "PPGw", "AR1w")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from trufm.mat_reader import available_channels


DEFAULT_ROOT = PROJECT_ROOT / "data/processed/tru_s1024_k120_fh60_m20_v01"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_ROOT / "sampling_manifest_private.csv")
    parser.add_argument("--parquet-dir", type=Path, default=DEFAULT_ROOT / "parquet")
    parser.add_argument("--raw-files-per-year", type=int, default=200,
                        help="Deterministic raw-file sample per year; 0 audits every manifest source file.")
    parser.add_argument("--years", type=str, default=None,
                        help="Optional comma-separated calendar years, e.g. 2009,2010.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def rows_for_counts(kind: str, counts: dict[int, Counter], totals: Counter) -> list[dict]:
    rows: list[dict] = []
    for year in sorted(totals):
        row = {"source": kind, "year": year, "n": totals[year]}
        for channel in CHANNELS:
            n = counts[year][channel]
            row[f"{channel}_n"] = n
            row[f"{channel}_pct"] = round(100 * n / totals[year], 2) if totals[year] else 0.0
        rows.append(row)
    return rows


def main() -> int:
    args = parse_args()
    manifest = pd.read_csv(args.manifest, usecols=["year", "source_file_hash", "source_path"])
    years = {int(year) for year in args.years.split(",")} if args.years else None
    if years is not None:
        manifest = manifest[manifest["year"].isin(years)]
    sources = manifest.drop_duplicates("source_file_hash")
    raw_counts: dict[int, Counter] = defaultdict(Counter)
    raw_totals: Counter = Counter()

    for year, group in sources.groupby("year", sort=True):
        if args.raw_files_per_year > 0 and len(group) > args.raw_files_per_year:
            group = group.sample(args.raw_files_per_year, random_state=args.seed + int(year))
        for row in group.itertuples(index=False):
            raw_totals[int(year)] += 1
            try:
                for channel in available_channels(Path(row.source_path), list(CHANNELS)):
                    raw_counts[int(year)][channel] += 1
            except OSError as exc:
                raw_counts[int(year)]["read_error"] += 1
                print(f"RAW_READ_ERROR year={year} path={row.source_path} error={exc}")

    segment_counts: dict[int, Counter] = defaultdict(Counter)
    segment_totals: Counter = Counter()
    for parquet_path in sorted(args.parquet_dir.glob("*.parquet")):
        parquet = pq.ParquetFile(parquet_path)
        for batch in parquet.iter_batches(columns=["year", "channel_mask"], batch_size=65_536):
            columns = batch.to_pydict()
            for year, mask in zip(columns["year"], columns["channel_mask"]):
                year = int(year)
                if years is not None and year not in years:
                    continue
                segment_totals[year] += 1
                for channel, present in zip(CHANNELS, mask):
                    segment_counts[year][channel] += bool(present)

    rows = rows_for_counts("raw_mat_file", raw_counts, raw_totals)
    rows += rows_for_counts("parquet_segment", segment_counts, segment_totals)
    out = args.output or DEFAULT_ROOT / "channel_availability_by_year.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)

    table = pd.DataFrame(rows)
    for source in ("raw_mat_file", "parquet_segment"):
        print("\n" + source)
        print(table[table.source == source][["year", "n", *[f"{c}_pct" for c in CHANNELS]]].to_string(index=False))
    print(f"\nWrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
