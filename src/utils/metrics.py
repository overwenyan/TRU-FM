import torch
import numpy as np
from scipy.stats import pearsonr


# ── Binary classification metrics ─────────────────────────────────────────────

def compute_binary_metrics(labels, scores, threshold=None,
                            threshold_criterion='challenge_score'):
    """
    Compute AUROC, challenge score, sensitivity, specificity, F1 for binary tasks.

    threshold_criterion:
        'challenge_score' — maximize (TP+TN)/(TP+TN+FP+5*FN)  [PhysioNet VT]
        'balanced'        — maximize (sensitivity + specificity) / 2

    If threshold is None, the best threshold is found by grid search over [0.05, 0.90].
    """
    from sklearn.metrics import roc_auc_score
    labels = np.array(labels)
    scores = np.array(scores)
    auroc  = float(roc_auc_score(labels, scores)) if len(np.unique(labels)) > 1 else 0.5

    def _score(t):
        preds = (scores >= t).astype(int)
        tp = ((preds == 1) & (labels == 1)).sum()
        tn = ((preds == 0) & (labels == 0)).sum()
        fp = ((preds == 1) & (labels == 0)).sum()
        fn = ((preds == 0) & (labels == 1)).sum()
        if threshold_criterion == 'challenge_score':
            return (tp + tn) / max(tp + tn + fp + 5 * fn, 1)
        return (tp / max(tp + fn, 1) + tn / max(tn + fp, 1)) / 2  # balanced

    if threshold is None:
        best_score, best_thresh = -1.0, 0.5
        for t in np.arange(0.05, 0.95, 0.05):
            s = _score(float(t))
            if s > best_score:
                best_score, best_thresh = s, float(t)
        threshold = best_thresh

    preds = (scores >= threshold).astype(int)
    tp = ((preds == 1) & (labels == 1)).sum()
    tn = ((preds == 0) & (labels == 0)).sum()
    fp = ((preds == 1) & (labels == 0)).sum()
    fn = ((preds == 0) & (labels == 1)).sum()
    chal = (tp + tn) / max(tp + tn + fp + 5 * fn, 1)
    sens = tp / max(tp + fn, 1)
    spec = tn / max(tn + fp, 1)
    f1   = 2 * tp / max(2 * tp + fp + fn, 1)
    return {
        'auroc': auroc, 'challenge_score': float(chal),
        'threshold': float(threshold),
        'sensitivity': float(sens), 'specificity': float(spec), 'f1': float(f1),
        'tp': int(tp), 'tn': int(tn), 'fp': int(fp), 'fn': int(fn),
        'n_pos': int(labels.sum()), 'n_neg': int((labels == 0).sum()),
    }


def compute_multilabel_metrics(labels, probs, label_names, threshold=0.5,
                                include_auprc=True):
    """
    Compute per-label and macro AUROC (and AUPRC) for multilabel classification.

    labels, probs : (N, n_classes) numpy arrays
    label_names   : list of class name strings
    include_auprc : include average precision score (slower; set False for speed)

    Returns dict with per_label list, macro_auroc, and optionally macro_auprc.
    """
    from sklearn.metrics import roc_auc_score, average_precision_score
    per_label, aurocs, auprcs = [], [], []
    preds = (probs >= threshold).astype(int)

    for i, name in enumerate(label_names):
        y_true = labels[:, i]
        y_prob = probs[:, i]
        y_pred = preds[:, i]
        n_pos  = int(y_true.sum())

        if n_pos == 0 or n_pos == len(y_true):
            per_label.append({'name': name, 'n_pos': n_pos,
                               'auroc': None, 'auprc': None,
                               'sensitivity': 0.0, 'specificity': 0.0})
            continue

        try:    auroc = float(roc_auc_score(y_true, y_prob))
        except: auroc = 0.0
        auprc = None
        if include_auprc:
            try:    auprc = float(average_precision_score(y_true, y_prob))
            except: auprc = 0.0

        tp = int(((y_pred == 1) & (y_true == 1)).sum())
        tn = int(((y_pred == 0) & (y_true == 0)).sum())
        fp = int(((y_pred == 1) & (y_true == 0)).sum())
        fn = int(((y_pred == 0) & (y_true == 1)).sum())
        sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0

        per_label.append({'name': name, 'n_pos': n_pos,
                           'auroc': auroc, 'auprc': auprc,
                           'sensitivity': sens, 'specificity': spec,
                           'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn})
        aurocs.append(auroc)
        if include_auprc and auprc is not None:
            auprcs.append(auprc)

    result = {
        'per_label':   per_label,
        'macro_auroc': float(np.mean(aurocs)) if aurocs else 0.0,
    }
    if include_auprc:
        result['macro_auprc'] = float(np.mean(auprcs)) if auprcs else 0.0
    return result

def bootstrap_auroc_ci(y_true, y_score, n_boot=1000, ci=0.95, seed=0):
    """Bootstrap CI for binary AUROC. Returns (lower, upper)."""
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed)
    y_true, y_score = np.array(y_true), np.array(y_score)
    n = len(y_true)
    boot = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt, ys = y_true[idx], y_score[idx]
        if len(np.unique(yt)) < 2:
            continue
        boot.append(float(roc_auc_score(yt, ys)))
    if not boot:
        return None, None
    alpha = (1 - ci) / 2
    return float(np.quantile(boot, alpha)), float(np.quantile(boot, 1 - alpha))


def bootstrap_multilabel_auroc_ci(y_true, y_score, n_boot=1000, ci=0.95, seed=0):
    """Bootstrap CI for per-class and macro AUROC (multilabel).

    y_true, y_score: (N, n_classes) arrays.
    Returns {'macro': (lo, hi), 'per_class': [(lo, hi), ...]}.
    """
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed)
    y_true, y_score = np.array(y_true), np.array(y_score)
    n, n_classes = y_true.shape
    boot_macros = []
    boot_per = [[] for _ in range(n_classes)]
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt, ys = y_true[idx], y_score[idx]
        class_a = []
        for c in range(n_classes):
            if len(np.unique(yt[:, c])) < 2:
                continue
            a = float(roc_auc_score(yt[:, c], ys[:, c]))
            boot_per[c].append(a)
            class_a.append(a)
        if class_a:
            boot_macros.append(float(np.mean(class_a)))
    alpha = (1 - ci) / 2
    def _ci(vals):
        if not vals:
            return None, None
        return float(np.quantile(vals, alpha)), float(np.quantile(vals, 1 - alpha))
    return {'macro': _ci(boot_macros), 'per_class': [_ci(boot_per[c]) for c in range(n_classes)]}


def calculate_prd(pred, target):
    """
    Percent Root Mean Square Difference (PRD).
    Standard metric for ECG compression/reconstruction quality.
    """
    diff = target - pred
    numerator = torch.sum(diff ** 2)
    denominator = torch.sum(target ** 2)
    
    # Avoid division by zero
    if denominator < 1e-6:
        return 0.0
        
    return torch.sqrt(numerator / denominator).item() * 100

def calculate_pearson(pred, target):
    """
    Pearson Correlation Coefficient (PCC).
    Measures shape similarity independent of amplitude scaling.
    """
    # Flatten to vectors
    vx = pred - torch.mean(pred)
    vy = target - torch.mean(target)
    
    cost = torch.sum(vx * vy)
    divisor = torch.sqrt(torch.sum(vx ** 2) * torch.sum(vy ** 2))
    
    if divisor < 1e-6:
        return 0.0
        
    return (cost / divisor).item()

def calculate_snr(pred, target):
    """
    Signal-to-Noise Ratio (dB).
    """
    noise_power = torch.sum((target - pred) ** 2)
    signal_power = torch.sum(target ** 2)

    if noise_power < 1e-6:
        return 100.0 # Perfect reconstruction

    return 10 * torch.log10(signal_power / noise_power).item()


# ── Masked numpy metrics (used in pretrain validation + viz) ──────────────────

def get_contiguous_segments(mask_1d):
    """Return list of (start, end) index pairs for contiguous True runs in mask_1d."""
    segments, in_seg, start = [], False, 0
    for i, v in enumerate(mask_1d):
        if v and not in_seg:
            in_seg, start = True, i
        elif not v and in_seg:
            in_seg = False
            segments.append((start, i - 1))
    if in_seg:
        segments.append((start, len(mask_1d) - 1))
    return segments


def sample_difficulty(signal, mask_1d):
    """Difficulty score: total signal range across masked segments / sqrt(n_masked)."""
    total_masked = int(mask_1d.sum())
    if total_masked < 2:
        return 0.0
    segs = get_contiguous_segments(mask_1d.astype(bool))
    range_sum = sum(
        float(np.max(signal[s:e + 1]) - np.min(signal[s:e + 1]))
        for s, e in segs if e >= s
    )
    return range_sum / np.sqrt(total_masked + 1)


def pearson_cc_masked(pred, target, mask):
    """Pearson correlation coefficient on masked positions only."""
    idx = mask.astype(bool)
    if idx.sum() < 2:
        return 0.0
    p, t = pred[idx], target[idx]
    if np.std(p) < 1e-8 or np.std(t) < 1e-8:
        return 0.0
    r, _ = pearsonr(p, t)
    return float(r) if np.isfinite(r) else 0.0


def snr_masked(pred, target, mask):
    """Signal-to-noise ratio (dB) on masked positions only."""
    idx = mask.astype(bool)
    if idx.sum() < 2:
        return 0.0
    t  = target[idx]
    e  = pred[idx] - t
    sp = float(np.mean(t ** 2))
    ep = float(np.mean(e ** 2))
    if sp < 1e-12 or ep < 1e-12:
        return 0.0
    return float(10 * np.log10(sp / ep))


def select_hardest_samples(originals, masks, num_samples=3):
    """Return indices of the num_samples highest-difficulty examples in the batch."""
    scores = [sample_difficulty(originals[i], masks[i]) for i in range(originals.shape[0])]
    n = min(num_samples, len(scores))
    return np.argsort(scores)[-n:][::-1]