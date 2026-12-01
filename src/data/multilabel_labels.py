"""
Shared multilabel taxonomy and dataset for 8-class ICU alarm classification.

Used by finetune_mamba1_mc_multilabel.py and finetune_t5_mc_multilabel.py.
"""

import re
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset

from src.data.multichannel_dataset import normalize_schema, FLAT_STD_THRESHOLD
from src.models.mamba1_multichannel import CHANNELS_ORDER, CHANNEL_TO_IDX

# ── Label taxonomy ────────────────────────────────────────────────────────────

LABEL_NAMES = [
    'ventricular',   # 0
    'asystole',      # 1
    'bradycardia',   # 2
    'tachycardia',   # 3
    'spo2',          # 4
    'hemodynamic',   # 5
    'respiratory',   # 6
    'ischemia',      # 7
]
N_LABELS = len(LABEL_NAMES)

# Regex rules — first match wins per alarm string
# Each tuple: (pattern, label_index)
_LABEL_RULES = [
    # ventricular — must come before tachycardia
    (r'v[\s_]*tach',                               0),
    (r'v[\s_]*fib',                                0),
    (r'^v[\s_]*ach',                               0),
    (r'vent.*tachy',                               0),
    (r'r[\s_]*on[\s_]*t',                          0),
    # asystole
    (r'asys',                                      1),
    (r'\bpause\b',                                 1),
    # bradycardia
    (r'v[\s_]*brady',                              2),
    (r'hr[\s_]*lo\b',                              2),
    (r'hr[\s_]*low\b',                             2),
    (r'\bbrady\b',                                 2),
    # tachycardia
    (r'^achy',                                     3),
    (r'hr[\s_]*hi\b',                              3),
    (r'hr[\s_]*high\b',                            3),
    (r'\btachy\b',                                 3),
    # spo2
    (r'spo2',                                      4),
    (r'sp[\s_]*o2',                                4),
    (r'desat',                                     4),
    (r'svo2',                                      4),
    # hemodynamic
    (r'art\d*[\s_]*(sys|dia|mean|m|s|d)[\s_]*(hi|lo|high|low)', 5),
    (r'art\d*[\s_]*(m|s|d)[\s_]*(hi|lo)\b',       5),
    (r'\bnbp\b',                                   5),
    (r'nibp',                                      5),
    (r'sys[\s_]*(hi|lo|high|low)\b',               5),
    (r'map[\s_]*(hi|lo|high|low)\b',               5),
    (r'cvp\d*[\s_]*(m|mean|dia)[\s_]*(hi|lo|high|low)', 5),
    (r'pa\d+[\s_]*(dia|sys|mean)[\s_]*(hi|lo|high|low)', 5),
    (r'cpp\d*[\s_]*(hi|lo|high|low)',              5),
    (r'icp\d*[\s_]*(m|mean)[\s_]*(hi|lo|high|low)', 5),
    (r'fem\d*[\s_]*m[\s_]*(hi|lo)',                5),
    # respiratory
    (r'\bapnea\b',                                 6),
    (r'etco2',                                     6),
    (r'fico2',                                     6),
    (r'rr[\s_]*co2',                               6),
    (r'no[\s_]*breath',                            6),
    (r'\brr[\s_]*(hi|lo|high|low)\b',              6),
    # ischemia (ST changes)
    (r'^st[\s_-]',                                 7),
]

_COMPILED_RULES = [(re.compile(p, re.IGNORECASE), idx) for p, idx in _LABEL_RULES]


def alarm_to_label_vector(alarm_str: str) -> np.ndarray:
    """Convert a raw alarm string to a (N_LABELS,) float32 multi-hot vector.
    Returns zero vector if no rule matches (unknown alarm).
    """
    vec = np.zeros(N_LABELS, dtype=np.float32)
    s   = str(alarm_str).strip()
    for pattern, label_idx in _COMPILED_RULES:
        if pattern.search(s):
            vec[label_idx] = 1.0
            return vec      # first match wins — single label per alarm
    return vec              # all zeros = unknown, excluded from loss


def build_alarm_lookup(csv_path: Path) -> dict:
    """Build a dict: (patient_id, alarm_time_floor_s) → (N_LABELS,) float32 array."""
    csv_path = Path(csv_path)
    if not csv_path.exists():
        logging.warning(f"[MultiLabelDataset] CSV not found: {csv_path}")
        return {}
    try:
        df = pd.read_csv(str(csv_path), dtype={'fname': str}, low_memory=False)
        df.columns = [c.strip().lower() for c in df.columns]

        if 'fname' in df.columns:
            df['_pid'] = df['fname'].str.strip().str.replace('.mat', '', regex=False)
        elif 'patient_id' in df.columns:
            df['_pid'] = df['patient_id'].astype(str).str.strip()
        else:
            logging.warning(f"[MultiLabelDataset] No fname/patient_id in {csv_path.name}")
            return {}

        time_col = 'hl7time' if 'hl7time' in df.columns else 'alarm_time'
        df['_t'] = pd.to_datetime(df[time_col]).dt.floor('s')

        alarm_col = 'alarm' if 'alarm' in df.columns else None
        if alarm_col is None:
            logging.warning(f"[MultiLabelDataset] No alarm column in {csv_path.name}")
            return {}

        lookup = {}
        for _, row in df.iterrows():
            key = (str(row['_pid']), row['_t'])
            vec = alarm_to_label_vector(str(row[alarm_col]))
            if key in lookup:
                lookup[key] = np.clip(lookup[key] + vec, 0, 1)
            else:
                lookup[key] = vec

        logging.info(f"[MultiLabelDataset] Loaded {len(lookup)} keys from {csv_path.name}")
        return lookup
    except Exception as e:
        logging.error(f"[MultiLabelDataset] Failed to load {csv_path}: {e}")
        return {}


def get_multilabel_from_lookup(row, lookup: dict) -> np.ndarray:
    """Look up label vector for a parquet row. Returns zero vector if not found."""
    try:
        pid = str(row['patient_id']).strip()
        t   = pd.Timestamp(row['alarm_time']).floor('s')
        return lookup.get((pid, t), np.zeros(N_LABELS, dtype=np.float32))
    except Exception:
        return np.zeros(N_LABELS, dtype=np.float32)


# ── Dataset ───────────────────────────────────────────────────────────────────

class MultiLabelFinetuneDataset(Dataset):
    """Multi-channel multi-label ICU alarm classification dataset.

    Returns per row:
        signals      : (C, L) float32  — z-scored, present channels only
        channel_ids  : (C,)   int64    — channel type indices 0-4
        channel_mask : (C,)   bool     — all True (present channels only)
        labels       : (N_LABELS,) float32 — multi-hot alarm label vector
    """

    def __init__(self, parquet_paths,
                 alarm_csv_2024: Path = Path("data/metadata/alarm_filelog_match_for2024_fileexist(Sheet1).csv"),
                 alarm_csv_2025: Path = Path("data/metadata/alarm_filelog_match_for_sampling_2025(Sheet1).csv"),
                 vtach_csv:      Path = Path("data/metadata/vtach_db_table_DEI(Sheet1).csv"),
                 window_size:    int   = 1024,
                 flat_signal_threshold: float = FLAT_STD_THRESHOLD,
                 cache_signals:  bool  = False,
                 min_channels:   int   = 1):

        self.window_size           = window_size
        self.flat_signal_threshold = flat_signal_threshold
        self.cache_signals         = cache_signals
        self.min_channels          = min_channels

        lookup_2024  = build_alarm_lookup(alarm_csv_2024)
        lookup_2025  = build_alarm_lookup(alarm_csv_2025)

        vtach_lookup = {}
        if Path(vtach_csv).exists():
            df_vt = pd.read_csv(str(vtach_csv), dtype={'fname': str}, low_memory=False)
            df_vt.columns = [c.strip().lower() for c in df_vt.columns]
            df_vt['_pid'] = df_vt['fname'].str.strip().str.replace('.mat', '', regex=False)
            df_vt['_t']   = pd.to_datetime(df_vt['hl7time']).dt.floor('s')
            for _, row in df_vt.iterrows():
                key = (str(row['_pid']), row['_t'])
                vec = np.zeros(N_LABELS, dtype=np.float32)
                vec[0] = 1.0  # ventricular
                vtach_lookup[key] = vec
            logging.info(f"[MultiLabelDataset] VTach lookup: {len(vtach_lookup)} keys")

        # Merge: vtach overrides alarm string classification for label 0
        self._lookup: dict = {}
        for k, v in lookup_2024.items():
            self._lookup[k] = v.copy()
        for k, v in lookup_2025.items():
            if k in self._lookup:
                self._lookup[k] = np.clip(self._lookup[k] + v, 0, 1)
            else:
                self._lookup[k] = v.copy()
        for k, v in vtach_lookup.items():
            if k in self._lookup:
                self._lookup[k][0] = 1.0
            else:
                self._lookup[k] = v.copy()

        logging.info(f"[MultiLabelDataset] Merged lookup: {len(self._lookup)} unique keys")

        self._patient_ids       = []
        self._labels            = []
        self._index             = []
        self._signals_cache     = []
        self._channel_ids_cache = []

        logging.info(f"[MultiLabelDataset] Indexing {len(parquet_paths)} parquet files...")
        skipped         = 0
        label_counts    = np.zeros(N_LABELS, dtype=np.int64)
        rows_with_label = 0
        rows_total      = 0

        for p in parquet_paths:
            try:
                df      = pd.read_parquet(str(p))
                df      = normalize_schema(df)
                has_pid = 'patient_id' in df.columns
                has_at  = 'alarm_time' in df.columns

                for row_idx, row in df.iterrows():
                    present_channels, present_signals = [], []
                    for ch in CHANNELS_ORDER:
                        if ch not in df.columns:
                            continue
                        x = row[ch]
                        if x is None:
                            continue
                        arr = np.array(x, dtype=np.float32) \
                              if not isinstance(x, np.ndarray) else x
                        if len(arr) < window_size:
                            continue
                        arr = arr[:window_size]
                        if arr.std() < flat_signal_threshold:
                            continue
                        present_channels.append(CHANNEL_TO_IDX[ch])
                        present_signals.append(arr)

                    if len(present_channels) < min_channels:
                        skipped += 1
                        continue

                    label_vec = get_multilabel_from_lookup(row, self._lookup) \
                                if has_pid and has_at \
                                else np.zeros(N_LABELS, dtype=np.float32)

                    rows_total += 1
                    if label_vec.sum() > 0:
                        rows_with_label += 1
                        label_counts += label_vec.astype(np.int64)

                    self._patient_ids.append(str(row['patient_id']) if has_pid else '')
                    self._labels.append(label_vec)

                    if cache_signals:
                        sigs = np.nan_to_num(np.stack(present_signals, axis=0))
                        self._signals_cache.append(sigs)
                        self._channel_ids_cache.append(
                            np.array(present_channels, dtype=np.int64))
                    else:
                        self._index.append((str(p), int(row_idx)))

            except Exception as e:
                logging.warning(f"[MultiLabelDataset] Could not index {p}: {e}")

        logging.info(f"[MultiLabelDataset] Indexed {rows_total} rows | "
                     f"With label: {rows_with_label} | Skipped: {skipped}")
        logging.info(f"[MultiLabelDataset] Label counts per class:")
        for i, name in enumerate(LABEL_NAMES):
            pct = 100 * label_counts[i] / max(rows_total, 1)
            logging.info(f"  {i} {name:<15}: {label_counts[i]:>7,}  ({pct:5.1f}%)")

        self._label_counts = label_counts
        self._rows_total   = rows_total

    def __len__(self):
        return len(self._labels)

    def get_pos_weights(self) -> torch.Tensor:
        """Returns (N_LABELS,) pos_weight tensor for BCEWithLogitsLoss.
        pos_weight[i] = n_neg_i / n_pos_i, clipped to [1, 200].
        """
        weights = []
        for i in range(N_LABELS):
            n_pos = int(self._label_counts[i])
            n_neg = self._rows_total - n_pos
            if n_pos == 0:
                weights.append(200.0)
                logging.warning(f"[MultiLabelDataset] Label {i} ({LABEL_NAMES[i]}) has 0 positives.")
            else:
                weights.append(float(np.clip(n_neg / n_pos, 1.0, 200.0)))
        w = torch.tensor(weights, dtype=torch.float32)
        logging.info(f"[MultiLabelDataset] pos_weights: "
                     + " | ".join(f"{LABEL_NAMES[i]}={w[i]:.1f}" for i in range(N_LABELS)))
        return w

    def __getitem__(self, idx):
        label_vec = self._labels[idx]

        if self.cache_signals:
            sigs   = self._signals_cache[idx].copy()
            ch_ids = self._channel_ids_cache[idx].copy()
        else:
            file_path, row_idx = self._index[idx]
            try:
                with pa.OSFile(str(file_path), "rb") as _pf:
                    df = pq.read_table(_pf).to_pandas()
                df  = normalize_schema(df)
                row = df.iloc[row_idx]
            except Exception:
                return self._empty_sample()

            present_channels, present_signals = [], []
            for ch in CHANNELS_ORDER:
                if ch not in df.columns:
                    continue
                x = row[ch]
                if x is None:
                    continue
                arr = np.array(x, dtype=np.float32) \
                      if not isinstance(x, np.ndarray) else x
                if len(arr) < self.window_size:
                    continue
                arr = arr[:self.window_size]
                if arr.std() < self.flat_signal_threshold:
                    continue
                present_channels.append(CHANNEL_TO_IDX[ch])
                present_signals.append(arr)

            if not present_channels:
                return self._empty_sample()

            sigs   = np.nan_to_num(np.stack(present_signals, axis=0))
            ch_ids = np.array(present_channels, dtype=np.int64)

        C, L = sigs.shape
        norm  = np.zeros_like(sigs)
        for c in range(C):
            std     = np.nanstd(sigs[c])
            norm[c] = (sigs[c] - np.nanmean(sigs[c])) / (std if std > 1e-6 else 1.0)

        return (
            torch.from_numpy(norm).float(),
            torch.from_numpy(ch_ids),
            torch.ones(C, dtype=torch.bool),
            torch.from_numpy(label_vec),
        )

    def _empty_sample(self):
        return (
            torch.zeros(1, self.window_size),
            torch.tensor([1], dtype=torch.int64),
            torch.ones(1, dtype=torch.bool),
            torch.zeros(N_LABELS, dtype=torch.float32),
        )


def multilabel_collate_fn(batch):
    """Pad variable-C batches to max_C channels."""
    max_c = max(b[0].shape[0] for b in batch)
    L, B  = batch[0][0].shape[1], len(batch)

    signals_out = torch.zeros(B, max_c, L)
    ch_ids_out  = torch.zeros(B, max_c, dtype=torch.int64)
    ch_mask_out = torch.zeros(B, max_c, dtype=torch.bool)
    labels_out  = torch.zeros(B, N_LABELS)

    for i, (sig, ch_ids, ch_mask, labels) in enumerate(batch):
        c = sig.shape[0]
        signals_out[i, :c] = sig
        ch_ids_out[i, :c]  = ch_ids
        ch_mask_out[i, :c] = ch_mask
        labels_out[i]      = labels

    return signals_out, ch_ids_out, ch_mask_out, labels_out
