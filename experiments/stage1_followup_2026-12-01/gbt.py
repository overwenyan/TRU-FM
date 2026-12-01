"""Validate LightGBM on features of the original Stage 1 waveform windows."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.signal import find_peaks
from sklearn.metrics import average_precision_score

from experiment_a import bootstrap


def features(path, fs):
    with np.load(path) as file:
        signals = file["signals"]
    result = []
    for j in range(signals.shape[1]):
        segments = signals[:, j, :]
        samples = segments.ravel()
        means = segments.mean(1)
        result.extend([samples.mean(), samples.std(), samples.min(), samples.max(),
                       np.polyfit(np.arange(len(means)), means, 1)[0],
                       np.mean(np.abs(np.diff(segments, axis=1))),
                       np.quantile(samples, .95) - np.quantile(samples, .05)])
        peaks = find_peaks(samples, distance=int(.28 * fs), prominence=.7)[0]
        intervals = np.diff(peaks) / fs
        intervals = intervals[(intervals >= .3) & (intervals <= 2)]
        result.extend([60 / np.median(intervals) if intervals.size else np.nan,
                       intervals.std() if intervals.size > 1 else np.nan,
                       np.sqrt(np.mean(np.diff(intervals) ** 2)) if intervals.size > 1 else np.nan])
    return result


def trend_features(row):
    import h5py

    waveform = Path(row.waveform_path)
    start = row.window_start_matlab_datenum
    end = start + row.segment_count * row.segment_samples / row.sample_rate_hz / 86400
    channels = ("HR", "SPO2", "RR", "NBPS", "NBPD", "NBPM", "AR1S", "AR1D", "AR1M", "CO2EX")
    result = []
    coverage = 0
    try:
        with h5py.File(waveform.parent.parent / "trend" / waveform.name) as handle:
            for channel in channels:
                stats = [np.nan] * 4
                if channel in handle and channel + "_time" in handle:
                    values = np.asarray(handle[channel]).reshape(-1)
                    times = np.asarray(handle[channel + "_time"]).reshape(-1)
                    if values.size == times.size and values.dtype.kind == times.dtype.kind == "f":
                        keep = (times >= start) & (times < end) & np.isfinite(values)
                        if keep.any():
                            v = values[keep]
                            stats = [v.mean(), v.std(), v.min(), v.max()]
                            coverage += 1
                result.extend(stats)
    except OSError:
        return [np.nan] * (4 * len(channels)), 0
    return result, coverage


def main():
    out = Path(__file__).resolve().parent
    base = Path("data/processed/ritmo_inh_stage1_4ch_imputed_v01")
    manifest = pd.read_csv(base / "case_manifest_private.csv")
    x = np.array([features(base / "waveform_cache" / f"{r.case_hash}.npz", r.sample_rate_hz)
                  for r in manifest.itertuples()])
    trend = "--trend" in sys.argv
    if trend:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=8) as pool:
            rows = list(pool.map(trend_features, manifest.itertuples()))
        coverage = pd.DataFrame({"split": manifest.split, "covered": [bool(r[1]) for r in rows]})
        counts = coverage.groupby("split").covered.agg(["sum", "count"]).to_dict()
        (out / "trend_coverage.json").write_text(json.dumps(counts, indent=2) + "\n")
        if not any(coverage.loc[coverage.split == "train", "covered"]):
            raise RuntimeError("No trend timestamps align in the training cohort")
        x = np.column_stack((x, np.asarray([r[0] for r in rows])))
    lookup = pd.DataFrame(x, index=manifest.case_hash)
    for protocol, path in [
        ("occurrence", base / "labels.csv"),
        ("timing_cohort_occurrence",
         Path("data/processed/ritmo_inh_stage1_early15_timing_v01/labels_with_timing.csv")),
    ]:
        labels = pd.read_csv(path)
        columns = [c for c in labels if c.startswith("label_")]
        train, val, test = [labels.loc[labels.split == split] for split in ("train", "val", "test")]
        active = [c for c in columns if train[c].sum() >= 10]
        for seed in (0, 1, 2):
            pred = np.zeros((len(test), len(columns)))
            chosen = {}
            for j, group in enumerate(columns):
                if group not in active:
                    continue
                candidates = []
                for leaves, trees in ((5, 50), (5, 150), (9, 50), (9, 150)):
                    params = dict(num_leaves=leaves, n_estimators=trees, learning_rate=.05,
                                  random_state=seed, bagging_fraction=.85, bagging_freq=1,
                                  feature_fraction=.85, n_jobs=2, verbosity=-1)
                    model = LGBMClassifier(**params).fit(lookup.loc[train.case_hash].values, train[group])
                    probability = model.predict_proba(lookup.loc[val.case_hash].values)[:, 1]
                    candidates.append((average_precision_score(val[group], probability), params, model))
                score, params, model = max(candidates, key=lambda item: item[0])
                chosen[group] = {"validation_ap": score, "params": params}
                pred[:, j] = model.predict_proba(lookup.loc[test.case_hash].values)[:, 1]
            y = test[columns].to_numpy()
            name = out / f"gbt_{'trend_' if trend else ''}{protocol}_s{seed}"
            np.savez_compressed(name.with_suffix(".npz"), targets=y, probabilities=pred,
                                label_columns=columns, case_hashes=test.case_hash.to_numpy(dtype=str))
            result = bootstrap(y, pred, columns, active)
            result.update(seed=seed, command=sys.argv, configuration=chosen, checkpoint=None,
                          git_commit=None, slurm_job_id=os.getenv("SLURM_JOB_ID"))
            name.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
