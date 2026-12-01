"""Bootstrap matched OOF metrics and differences for three-seed runs."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def load(paths):
    runs = []
    for path in paths:
        with np.load(path, allow_pickle=False) as source:
            order = np.argsort(source["case_hashes"])
            cases = source["case_hashes"][order]
            assert np.unique(cases).size == len(cases)
            runs.append((cases, source["label_columns"], source["targets"][order],
                         source["probabilities"][order], source["folds"][order]))
    return runs


def score(y, p):
    ap, auc = [], []
    for target, prob in zip(y.T, p.T):
        if target.any():
            ap.append(average_precision_score(target, prob))
            if not target.all():
                auc.append(roc_auc_score(target, prob))
    return np.asarray([np.mean(ap), np.mean(auc)])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--left", nargs=3, type=Path, required=True)
    parser.add_argument("--right", nargs=3, type=Path, required=True)
    args = parser.parse_args()
    left, right = load(args.left), load(args.right)
    cases, columns, y, _, folds = left[0]
    for indicator, labels, targets, _, fold_ids in left + right:
        if not all(np.array_equal(a, b) for a, b in
                   ((indicator, cases), (labels, columns), (targets, y), (fold_ids, folds))):
            raise ValueError("OOF cases, labels, targets or folds differ")
    lp = [r[3] for r in left]
    rp = [r[3] for r in right]

    def stack(index):
        a = np.mean([score(y[index], p[index]) for p in lp], axis=0)
        b = np.mean([score(y[index], p[index]) for p in rp], axis=0)
        return np.array([a, b, a - b])

    rng = np.random.default_rng(42)
    draws = np.asarray([stack(rng.integers(0, len(y), len(y))) for _ in range(1000)])
    result = {"cases": len(y), "labels": columns.tolist(), "pooled": stack(np.arange(len(y))).tolist(),
              "pooled_ci": np.nanquantile(draws, [.025, .975], axis=0).transpose(1, 2, 0).tolist()}
    seed_scores = []
    for a, b in zip(lp, rp):
        left_folds = np.mean([score(y[folds == k], a[folds == k]) for k in range(5)], axis=0)
        right_folds = np.mean([score(y[folds == k], b[folds == k]) for k in range(5)], axis=0)
        seed_scores.append([left_folds, right_folds, left_folds - right_folds])
    result["mean_over_folds_seed_mean"] = np.mean(seed_scores, axis=0).tolist()
    result["mean_over_folds_seed_sd"] = np.std(seed_scores, axis=0, ddof=1).tolist()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
