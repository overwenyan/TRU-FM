"""Reproducible metadata and waveform statistics for TRU-FM.

Metadata statistics are exhaustive. Waveform payload inspection is deliberately
sampled because VScutTRU is a large read-only network mount.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import h5py
import numpy as np
import pandas as pd


EXPECTED_COLUMNS = {
    "file_path", "year", "mrn", "date", "accountno", "Study_no",
    "traumano", "medrecno", "studyid", "pretraining",
}


def resolve_waveform_path(csv_path: object, waveform_root: Path) -> Path | None:
    """Translate a Windows VSCutTRU CSV path to the local read-only mount."""
    if pd.isna(csv_path) or not str(csv_path).strip():
        return None
    rel = str(csv_path).strip().replace("\\", "/").lstrip("/")
    rel = re.sub(r"^VSCutTRU/", "", rel, flags=re.IGNORECASE)
    return waveform_root / rel


def load_metadata(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    missing = EXPECTED_COLUMNS.difference(df.columns)
    if missing:
        raise ValueError(f"Missing expected columns: {sorted(missing)}")
    df["pretraining"] = pd.to_numeric(df["pretraining"], errors="raise").astype(int)
    df["year_numeric"] = pd.to_numeric(df["year"], errors="coerce").astype("Int64")
    df["date_parsed"] = pd.to_datetime(df["date"], errors="coerce")
    return df


def audit_metadata(csv_path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Return the normalized table and a JSON-serializable audit summary."""
    df = load_metadata(csv_path)
    has_path = df["file_path"].str.strip().ne("")
    has_ritmo = df["studyid"].str.strip().ne("")
    has_study = df["Study_no"].str.strip().ne("")

    nonblank_paths = df.loc[has_path, "file_path"].str.lower()
    expected_name = (
        df["mrn"] + "_" + df["date_parsed"].dt.strftime("%Y%m%d").fillna("")
        + "_" + df["accountno"] + ".mat"
    )
    actual_name = df["file_path"].str.replace("\\", "/", regex=False).str.rsplit("/", n=1).str[-1]
    path_year = df["file_path"].str.replace("\\", "/", regex=False).str.rsplit("/", n=2).str[-2]

    by_year = (
        df.assign(year=df["year"].replace("", "(blank)"))
        .groupby(["year", "pretraining"]).size().unstack(fill_value=0)
        .rename(columns={0: "excluded", 1: "pretraining"})
    )
    for col in ("excluded", "pretraining"):
        if col not in by_year:
            by_year[col] = 0
    by_year["total"] = by_year["excluded"] + by_year["pretraining"]

    summary = {
        "rows": len(df),
        "nonblank_paths": int(has_path.sum()),
        "unique_nonblank_paths": int(nonblank_paths.nunique()),
        "blank_paths": int((~has_path).sum()),
        "pretraining_counts": {str(k): int(v) for k, v in df["pretraining"].value_counts().sort_index().items()},
        "ritmo_cases": int(has_ritmo.sum()),
        "ritmo_pretraining_counts": {str(k): int(v) for k, v in df.loc[has_ritmo, "pretraining"].value_counts().sort_index().items()},
        "ritmo_with_path": int((has_ritmo & has_path).sum()),
        "ritmo_without_path": int((has_ritmo & ~has_path).sum()),
        "non_ritmo_excluded": int((~has_ritmo & df["pretraining"].eq(0)).sum()),
        "study_no_nonblank": int(has_study.sum()),
        "study_no_unique": int(df.loc[has_study, "Study_no"].nunique()),
        "paths_without_study_no": int((has_path & ~has_study).sum()),
        "unique_mrn": int(df.loc[df["mrn"].ne(""), "mrn"].nunique()),
        "unique_accounts": int(df.loc[df["accountno"].ne(""), "accountno"].nunique()),
        "date_min": df["date_parsed"].min().date().isoformat(),
        "date_max": df["date_parsed"].max().date().isoformat(),
        "filename_mismatches": int((has_path & actual_name.ne(expected_name)).sum()),
        "path_year_mismatches": int((has_path & path_year.ne(df["year"])).sum()),
        "year_table": by_year.reset_index().to_dict(orient="records"),
    }
    return df, summary


def stratified_sample(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Sample paths across year and pretraining status reproducibly."""
    eligible = df[df["file_path"].str.strip().ne("")].copy()
    if n <= 0:
        return eligible.iloc[0:0]
    if n >= len(eligible):
        return eligible
    groups = eligible.groupby(["year", "pretraining"], group_keys=False)
    counts = groups.size()
    exact = n * counts / counts.sum()
    allocation = np.floor(exact).astype(int)
    # Largest-remainder allocation is valid even when n < number of strata.
    remainder = n - int(allocation.sum())
    if remainder:
        fractional = (exact - allocation).sort_values(ascending=False)
        for idx in fractional.index[:remainder]:
            allocation.loc[idx] += 1
    pieces = []
    for key, count in allocation[allocation > 0].items():
        group = groups.get_group(key)
        pieces.append(group.sample(n=min(int(count), len(group)), random_state=seed))
    return pd.concat(pieces).sample(frac=1, random_state=seed).reset_index(drop=True)


def _dataset_records(h5: h5py.File) -> Iterable[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    def visitor(name: str, obj: h5py.Dataset) -> None:
        if isinstance(obj, h5py.Dataset):
            records.append({"dataset": name, "shape": list(obj.shape), "dtype": str(obj.dtype), "elements": int(obj.size)})
    h5.visititems(visitor)
    return records


def inspect_waveforms(
    df: pd.DataFrame,
    waveform_root: Path,
    sample_size: int = 200,
    seed: int = 42,
    read_values: bool = False,
) -> pd.DataFrame:
    """Inspect a stratified sample of MAT/HDF5 files on the source mount.

    With ``read_values=False`` only HDF5 metadata are read. This is the safe
    default for the network mount. Enabling value reads adds finite/min/max/mean
    statistics for datasets with numeric dtypes.
    """
    sample = stratified_sample(df, sample_size, seed)
    rows: list[dict[str, Any]] = []
    for _, item in sample.iterrows():
        path = resolve_waveform_path(item["file_path"], waveform_root)
        base = {
            "file_path": item["file_path"], "local_path": str(path),
            "year": item["year"], "pretraining": int(item["pretraining"]),
            "exists": bool(path and path.is_file()), "size_bytes": None,
            "hdf5_readable": False, "dataset": None, "shape": None,
            "dtype": None, "elements": None, "finite_fraction": None,
            "minimum": None, "maximum": None, "mean": None, "error": None,
        }
        if not base["exists"]:
            rows.append(base); continue
        try:
            base["size_bytes"] = path.stat().st_size
            with h5py.File(path, "r") as h5:
                datasets = list(_dataset_records(h5))
                if not datasets:
                    rows.append({**base, "hdf5_readable": True}); continue
                for record in datasets:
                    out = {**base, **record, "hdf5_readable": True}
                    if read_values and np.issubdtype(h5[record["dataset"]].dtype, np.number):
                        values = np.asarray(h5[record["dataset"]][...])
                        finite = np.isfinite(values)
                        out["finite_fraction"] = float(finite.mean()) if values.size else None
                        if finite.any():
                            valid = values[finite]
                            out.update(minimum=float(valid.min()), maximum=float(valid.max()), mean=float(valid.mean()))
                    rows.append(out)
        except Exception as exc:
            rows.append({**base, "error": f"{type(exc).__name__}: {exc}"})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--waveform-root", type=Path, default=Path("/home/gpu_worker7/VScutTRU"))
    parser.add_argument("--sample-size", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--read-values", action="store_true")
    parser.add_argument("--skip-waveforms", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=Path("reports"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    df, summary = audit_metadata(args.csv)
    (args.output_dir / "metadata_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if not args.skip_waveforms:
        waveform = inspect_waveforms(df, args.waveform_root, args.sample_size, args.seed, args.read_values)
        waveform.to_csv(args.output_dir / "waveform_sample_audit.csv", index=False)
        print(f"Wrote {len(waveform)} waveform dataset rows to {args.output_dir}")


if __name__ == "__main__":
    main()
