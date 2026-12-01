"""Attribute held-out LightGBM predictions and compare matched OOF scores."""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, "experiments/stage1_followup_2026-12-01")
from gbt import features, trend_features

WAVE = ("ECG1", "ECG2", "ECG3", "PPG")
WAVE_STATS = ("mean", "SD", "min", "max", "segment mean slope", "mean absolute step",
              "P95–P05 amplitude", "peak rate", "peak interval SD", "peak interval RMSSD")
TREND = ("HR", "SpO2", "RR", "NBP systolic", "NBP diastolic", "NBP mean",
         "arterial systolic", "arterial diastolic", "arterial mean", "end-tidal CO2")
TREND_STATS = ("mean", "SD", "min", "max")
NAMES = [("Waveform", ch, stat) for ch in WAVE for stat in WAVE_STATS]
NAMES += [("Trend", ch, stat) for ch in TREND for stat in TREND_STATS]


def scores(y, p):
    if not y.any() or y.all():
        return np.full(2, np.nan)
    return np.array([average_precision_score(y, p), roc_auc_score(y, p)])


def summary(y, a, b, folds):
    rng = np.random.default_rng(42)
    draws = rng.integers(0, len(y), size=(1000, len(y)))
    groups = []
    for j in range(y.shape[1]):
        def calc(i):
            left = np.mean([scores(y[i, j], p[i, j]) for p in a], axis=0)
            right = np.mean([scores(y[i, j], p[i, j]) for p in b], axis=0)
            return np.array([left, right, right - left])

        observed = calc(np.arange(len(y)))
        boot = np.array([calc(i) for i in draws])
        groups.append({"positive": int(y[:, j].sum()), "scores": observed.tolist(),
                       "difference_ci": np.nanquantile(boot[:, 2], [.025, .975], axis=0).T.tolist(),
                       "draws": boot})
    macro = np.nanmean([g.pop("draws") for g in groups], axis=0)
    point = np.mean([g["scores"] for g in groups], axis=0)
    fold_points = [
        np.nanmean([[np.mean([scores(y[folds == k, j], p[folds == k, j]) for p in pred], axis=0)
                     for j in range(y.shape[1])] for k in range(5)], axis=1)
        for pred in (a, b)
    ]
    return {"point": point.tolist(), "ci": np.quantile(macro, [.025, .975], axis=0).transpose(1, 2, 0).tolist(),
            "fold_mean": np.mean(fold_points, axis=1).tolist(),
            "fold_sd": np.std(fold_points, axis=1, ddof=1).tolist(), "groups": groups}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cohort", type=Path)
    parser.add_argument("models", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    rows = pd.read_csv(args.cohort / "case_manifest_private.csv")
    published = pd.read_csv(args.cohort / "fold_assignments.csv").set_index("case_hash")
    assert np.array_equal(published.loc[rows.case_hash, "fold"], rows.fold)
    with ThreadPoolExecutor(max_workers=8) as pool:
        trends = list(pool.map(trend_features, rows.itertuples(index=False)))
    wave = [features(Path(r.cache_path), r.sample_rate_hz) for r in rows.itertuples(index=False)]
    x = pd.DataFrame(np.column_stack((wave, [t[0] for t in trends])), index=rows.case_hash)
    for protocol in ("occurrence", "timing"):
        predictions = [[], []]
        contributions = np.zeros(len(NAMES))
        count = 0
        reference = None
        for m, name in enumerate(("wave", "wave_trend")):
            for seed in range(3):
                directory = args.models / f"{protocol}_{name}_seed{seed}"
                with np.load(directory / "oof_predictions.npz") as f:
                    ids, y, columns, folds, p = [f[k] for k in (
                        "case_hashes", "targets", "label_columns", "folds", "probabilities")]
                assert np.array_equal(published.loc[ids, "fold"], folds)
                if reference is None:
                    reference = (ids, y, columns, folds)
                assert all(np.array_equal(a, b) for a, b in zip(reference, (ids, y, columns, folds)))
                predictions[m].append(p)
                if m == 0:
                    continue
                for fold in range(5):
                    selected = folds == fold
                    heldout = x.loc[ids[selected]].to_numpy()
                    for j, label in enumerate(columns):
                        model = lgb.Booster(model_file=str(directory / f"fold{fold}" / f"{label}.txt"))
                        assert np.allclose(model.predict(heldout, num_threads=1), p[selected, j], atol=1e-10)
                        phi = model.predict(heldout, pred_contrib=True, num_threads=1)[:, :-1]
                        contributions += np.abs(phi).sum(axis=0)
                        count += len(phi)
        top = sorted(zip(NAMES, contributions / count), key=lambda t: -t[1])[:20]
        # Save attribution first so the longer bootstrap can be monitored independently.
        (args.out / f"{protocol}_shap.json").write_text(json.dumps(top, indent=2) + "\n")
        result = summary(y, *predictions, folds)
        result["labels"] = columns.tolist()
        (args.out / f"{protocol}_metrics.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
