"""Fit LightGBM on patient-grouped folds and save one OOF prediction per case."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

LEGACY = Path("experiments/stage1_followup_2026-12-01")
sys.path.insert(0, str(LEGACY))
from experiment_a import bootstrap
from gbt import features, trend_features


def fold_metrics(y, p):
    ap, auc = [], []
    for target, scores in zip(y.T, p.T):
        if target.any():
            ap.append(average_precision_score(target, scores))
            if not target.all():
                auc.append(roc_auc_score(target, scores))
    return [float(np.mean(values)) if values else None for values in (ap, auc)]


def run(labels, features_by_case, active, output, protocol, modality, seed):
    pred = np.full((len(labels), len(active)), np.nan)
    fold_results = []
    for fold in range(5):
        val_fold = (fold + 1) % 5
        train = labels.fold.ne(fold) & labels.fold.ne(val_fold)
        val = labels.fold.eq(val_fold)
        test = labels.fold.eq(fold)
        x_train = features_by_case.loc[labels.loc[train, "case_hash"]].to_numpy()
        x_val = features_by_case.loc[labels.loc[val, "case_hash"]].to_numpy()
        directory = output / f"{protocol}_{modality}_seed{seed}" / f"fold{fold}"
        directory.mkdir(parents=True, exist_ok=False)
        models = []
        chosen = {}
        for group in active:
            candidates = []
            for leaves, trees in ((5, 50), (5, 150), (9, 50), (9, 150)):
                params = dict(num_leaves=leaves, n_estimators=trees, learning_rate=.05,
                              random_state=seed, bagging_fraction=.85, bagging_freq=1,
                              feature_fraction=.85, n_jobs=2, verbosity=-1)
                model = LGBMClassifier(**params).fit(x_train, labels.loc[train, group])
                target = labels.loc[val, group]
                value = (float(average_precision_score(target, model.predict_proba(x_val)[:, 1]))
                         if target.any() else None)
                candidates.append((value, params, model))
            value, params, model = max(candidates, key=lambda x: -1 if x[0] is None else x[0])
            chosen[group] = {"validation_ap": value, "params": params}
            model.booster_.save_model(str(directory / f"{group}.txt"))
            models.append(model)
        x_test = features_by_case.loc[labels.loc[test, "case_hash"]].to_numpy()
        pred[test] = np.column_stack([m.predict_proba(x_test)[:, 1] for m in models])
        y = labels.loc[test, active].to_numpy()
        np.savez_compressed(directory / "test_predictions.npz", targets=y, probabilities=pred[test],
                            case_hashes=labels.loc[test, "case_hash"].to_numpy(dtype=str),
                            label_columns=np.asarray(active))
        fold_results.append(fold_metrics(y, pred[test]))
        (directory / "config.json").write_text(json.dumps(
            {"seed": seed, "fold": fold, "validation_fold": val_fold, "groups": chosen},
            indent=2) + "\n")
    assert np.isfinite(pred).all()
    targets = labels[active].to_numpy()
    directory = output / f"{protocol}_{modality}_seed{seed}"
    np.savez_compressed(directory / "oof_predictions.npz", targets=targets, probabilities=pred,
                        case_hashes=labels.case_hash.to_numpy(dtype=str), folds=labels.fold.to_numpy(),
                        label_columns=np.asarray(active))
    results = bootstrap(targets, pred, active, active)
    results["mean_fold_metrics"] = np.nanmean(
        np.asarray(fold_results, dtype=float)[:, :2], axis=0).tolist()
    results["fold_metrics"] = fold_results
    (directory / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cohort", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--embeddings", type=Path)
    parser.add_argument("--protocol", choices=("occurrence", "timing"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    import os
    from concurrent.futures import ThreadPoolExecutor

    (args.output / "provenance.json").write_text(json.dumps(
        {"command": sys.argv, "commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True).strip(),
         "slurm_job_id": os.getenv("SLURM_JOB_ID")}, indent=2) + "\n")
    manifest = pd.read_csv(args.cohort / "case_manifest_private.csv")
    wave = np.asarray([features(Path(r.cache_path), r.sample_rate_hz)
                       for r in manifest.itertuples(index=False)])
    with ThreadPoolExecutor(max_workers=8) as pool:
        trend = np.asarray([r[0] for r in pool.map(trend_features, manifest.itertuples(index=False))])
    feature_sets = {"wave": wave, "wave_trend": np.column_stack((wave, trend))}
    if args.embeddings:
        with np.load(args.embeddings) as embed:
            aligned = pd.DataFrame(embed["embeddings"], index=embed["case_hashes"]).loc[manifest.case_hash]
        feature_sets = {"late_fusion": np.column_stack((wave, trend, aligned.to_numpy()))}
    for protocol, filename in (("occurrence", "labels.csv"), ("timing", "labels_with_timing.csv")):
        if args.protocol and args.protocol != protocol:
            continue
        labels = pd.read_csv(args.cohort / filename).merge(
            manifest[["case_hash", "fold"]], on="case_hash", validate="one_to_one")
        columns = [c for c in labels if c.startswith("label_")]
        active = [group for group in columns if all(
            labels.loc[~labels.fold.isin([fold, (fold + 1) % 5]), group].sum() >= 10
            for fold in range(5))]
        for modality, values in feature_sets.items():
            by_case = pd.DataFrame(values, index=manifest.case_hash)
            for seed in (0, 1, 2):
                run(labels, by_case, active, args.output, protocol, modality, seed)


if __name__ == "__main__":
    main()
