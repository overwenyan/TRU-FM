"""Rebuild Stage 1 windows and assign both protocols to shared patient folds."""
import argparse
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from scripts.cache_ritmo_lsi_group_waveforms import normalize
from trufm.mat_reader import extract_channel
from trufm.ritmo_lsi_groups import GROUP_COLUMNS, in_hospital_mask


def waveform(task):
    row, output, original = task
    key = row["case_hash"]
    count = int(row["segment_count"])
    source = original / f"{key}.npz"
    if source.is_file():
        return key, count, str(source), "reused"
    try:
        with h5py.File(row["waveform_path"], "r") as handle:
            rate = float(row["sample_rate_hz"])
            size = int(row["segment_samples"])
            accepted = []
            positions = []
            for index in range(count):
                start = float(row["window_start_matlab_datenum"]) + index * size / rate / 86400
                channels = []
                for name in row["channels"].split(","):
                    values = extract_channel(handle, name, start, size, rate)
                    normalized = None if values is None or values.size != size else normalize(values, .5)
                    if normalized is None:
                        break
                    channels.append(normalized[0])
                else:
                    accepted.append(np.stack(channels))
                    positions.append(index)
    except (ValueError, OSError):
        return key, 0, "", "read_error"
    if not accepted:
        return key, 0, "", "no_usable_segments"
    dest = output / f"{key}.npz"
    np.savez_compressed(dest, signals=np.stack(accepted), positions=np.asarray(positions))
    return key, len(accepted), str(dest), "rebuilt"


def assign_folds(weights):
    """Use a seeded search to balance patient totals and both label protocols."""
    rng = np.random.default_rng(42)
    target = weights.sum(0) / 5
    scale = np.maximum(1, target)
    best = None
    best_cost = np.inf
    order = np.arange(len(weights))
    sizes = np.bincount(order % 5, minlength=5)
    for _ in range(4000):
        assignment = np.empty(len(weights), dtype=int)
        assignment[rng.permutation(order)] = order % 5
        totals = np.array([weights[assignment == fold].sum(0) for fold in range(5)])
        cost = np.sum((totals - target) ** 2 / scale)
        if cost < best_cost:
            best_cost = cost
            best = assignment.copy()
            assert np.array_equal(np.bincount(best), sizes)
    return best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=False, mode=0o700)
    cache = out / "waveform_cache"
    cache.mkdir()
    root = Path("data/processed")
    original = root / "ritmo_inh_stage1_4ch_v01"
    strict = root / "ritmo_inh_stage1_4ch_imputed_v01"
    cases = pd.read_csv(original / "case_manifest_private.csv").drop(columns="split")
    cases["studyid"] = cases.waveform_path.map(lambda x: Path(x).stem.strip().lower())
    registry = pd.read_csv("data/metadata/trufilelist_exclude_ritmo_pretraining.csv",
                           dtype=str, keep_default_na=False, usecols=["studyid", "mrn"])
    registry.studyid = registry.studyid.str.strip().str.lower()
    registry.mrn = registry.mrn.str.strip()
    registry = registry.loc[registry.studyid.ne("")].drop_duplicates()
    cases = cases.merge(registry, on="studyid", how="left", validate="one_to_one")
    if cases.mrn.isna().any() or cases.mrn.eq("").any():
        raise ValueError("Missing MRNs in candidate cases")
    args_iter = ((r, cache, strict / "waveform_cache") for r in cases.to_dict("records"))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(waveform, args_iter, chunksize=2))
    quality = pd.DataFrame(results, columns=["case_hash", "usable_segments", "cache_path", "status"])
    cases = cases.merge(quality, on="case_hash", validate="one_to_one")
    cases = cases.loc[cases.usable_segments > 0].copy()
    clinical = Path("/home/gpu_worker7/RITMO/RITMO Phase 2 Delivery Copy/database tables")
    demo = pd.read_csv(clinical / "demo_scores.csv", encoding="latin1",
                       usecols=["studyid", "HOSPITALARRIVALTIME"])
    demo.studyid = demo.studyid.str.strip().str.lower()
    demo["arrival"] = pd.to_datetime(demo.HOSPITALARRIVALTIME, format="mixed", errors="coerce")
    cases = cases.merge(demo[["studyid", "arrival"]], on="studyid", how="left", validate="one_to_one")
    cases["start"] = pd.to_datetime(cases.window_start_matlab_datenum - 719529, unit="D")
    cases["end"] = cases.start + pd.to_timedelta(
        cases.segment_count * cases.segment_samples / cases.sample_rate_hz, unit="s")
    delay = (cases.start - cases.arrival).dt.total_seconds() / 60
    cases["timing"] = delay.between(0, 15)
    events = pd.read_csv(clinical / "LSI.csv", encoding="latin1")
    events = events.loc[in_hospital_mask(events.In_hospital)].copy()
    events.studyid = events.studyid.str.strip().str.lower()
    events.lsi_group = events.lsi_group.str.strip()
    events["when"] = pd.to_datetime(events.timestamp, format="mixed", errors="coerce")
    events = events.merge(cases[["studyid", "case_hash", "start", "end", "arrival", "timing"]],
                          on="studyid", validate="many_to_one")
    future = events.loc[events.when > events.end]
    occurrence = future.loc[future.when <= future.start + pd.Timedelta(hours=4)]
    timed = future.loc[future.timing & (future.when <= future.arrival + pd.Timedelta(hours=4))]
    cases["case_weight"] = 1
    columns = list(GROUP_COLUMNS.values())
    for group, column in GROUP_COLUMNS.items():
        cases[column] = cases.case_hash.isin(occurrence.loc[occurrence.lsi_group.eq(group), "case_hash"])
        first = timed.loc[timed.lsi_group.eq(group)].groupby("case_hash").when.min()
        delta = (cases.case_hash.map(first) - cases.end).dt.total_seconds() / 60
        cases["bin_" + column[6:]] = (np.ceil(delta / 15) - 1).fillna(-1).astype(int)
        cases["timed_" + column] = delta.notna()

    patients = cases.groupby("mrn")[["case_weight", "timing", *columns,
                                      *["timed_" + c for c in columns]]].sum()
    patients["fold"] = assign_folds(patients.to_numpy())
    cases["fold"] = cases.mrn.map(patients.fold)
    # Publish only case hashes and fold indices. MRNs remain in memory.
    assert cases.groupby("mrn").fold.nunique().max() == 1
    cases[["case_hash", "fold", "timing"]].to_csv(out / "fold_assignments.csv", index=False)
    fields = ["case_hash", "waveform_path", "window_start_matlab_datenum", "segment_count",
              "segment_samples", "sample_rate_hz", "channels", "usable_segments", "cache_path", "fold"]
    cases[fields].to_csv(out / "case_manifest_private.csv", index=False)
    cases[["case_hash", *columns]].astype(dict.fromkeys(columns, int)).to_csv(
        out / "labels.csv", index=False)
    early = cases.loc[cases.timing].copy()
    bins = ["bin_" + c[6:] for c in columns]
    for column in columns:
        early[column] = early["timed_" + column].astype(int)
    early[["case_hash", *columns, *bins]].to_csv(out / "labels_with_timing.csv", index=False)
    summary = {"git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
               "cache_status": quality.status.value_counts().to_dict(), "fold_seed": 42}
    for name, frame in (("occurrence", cases), ("timing", early)):
        summary[name] = {
            "cases": len(frame), "patients": frame.mrn.nunique(),
            "positives": frame[columns].sum().to_dict(),
            "fold_cases": frame.groupby("fold").size().to_dict(),
            "fold_patients": frame.groupby("fold").mrn.nunique().to_dict(),
            "fold_positives": frame.groupby("fold")[columns].sum().to_dict(),
            "minimum_usable_segments": int(frame.usable_segments.min()),
            "median_usable_segments": float(frame.usable_segments.median()),
        }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
