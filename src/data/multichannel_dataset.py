"""
src/data/multichannel_dataset.py

MultiChannelParquetDataset — loads all available channels from v22_full parquets.

Each parquet row may contain any subset of:
    ECG1w, ECG2w, ECG3w, PPGw, AR1w

The dataset returns only the channels that are actually present and non-flat
in each row. The model handles variable-length token sequences naturally.

Returns per __getitem__:
    signals      : (C_present, L)  float32 — z-scored signals
    channel_ids  : (C_present,)    int64   — channel type indices (0-4)
    masks        : (C_present, L)  bool    — floating mask per channel
    channel_mask : (C_present,)    bool    — all True (present channels only)
    vtach_label  : scalar float32          — 1.0 if VTach, 0.0 otherwise (for future use)

Channel order is always sorted by CHANNELS_ORDER index — ECG1w first, AR1w last.
This ensures consistent ordering regardless of parquet column order.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset

CHANNELS_ORDER      = ['ECG1w', 'ECG2w', 'ECG3w', 'PPGw', 'AR1w']
CHANNEL_TO_IDX      = {ch: i for i, ch in enumerate(CHANNELS_ORDER)}
N_CHANNELS          = len(CHANNELS_ORDER)
FLAT_STD_THRESHOLD  = 1e-4


def extract_channel(x, target_channel: str):
    try:
        if isinstance(x, dict):
            return np.array(x[target_channel], dtype=np.float32) if target_channel in x else None
        if isinstance(x, (list, np.ndarray)):
            rows   = list(x)
            ch_idx = CHANNEL_TO_IDX.get(target_channel, 1)
            return np.array(rows[ch_idx], dtype=np.float32) if ch_idx < len(rows) else None
    except Exception:
        pass
    return None


def normalize_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Flatten segment_signals into per-channel columns if needed."""
    present = [ch for ch in CHANNELS_ORDER if ch in df.columns]
    if len(present) == N_CHANNELS:
        return df

    if 'segment_signals' not in df.columns:
        return df

    df = df.copy()
    for ch in CHANNELS_ORDER:
        if ch not in df.columns:
            df[ch] = df['segment_signals'].apply(lambda x: extract_channel(x, ch))
    return df


class MultiChannelParquetDataset(Dataset):
    """
    Multi-channel dataset for v22_full parquets.
    Supports cache_signals and floating_mask — identical semantics to LazyParquetDataset.

    Args:
        parquet_paths        : list of parquet file paths
        window_size          : signal length (default 1024)
        patch_size           : patch size for mask generation (default 8)
        flat_signal_threshold: std threshold to skip flat/dead signals
        cache_signals        : load all signals into RAM at init
        floating_mask        : generate fresh random mask per __getitem__
        mask_ratio_range     : (min, max) mask ratio for floating mask
        min_channels         : minimum channels required per row (default 1)
    """

    def __init__(self, parquet_paths, window_size: int = 1024, patch_size: int = 8,
                 flat_signal_threshold: float = FLAT_STD_THRESHOLD,
                 cache_signals: bool = False, floating_mask: bool = False,
                 mask_ratio_range: tuple = (0.10, 0.25), min_channels: int = 1,
                 exclude_patient_ids: set = None, include_channels=None):

        self.window_size           = window_size
        self.patch_size            = patch_size
        self.flat_signal_threshold = flat_signal_threshold
        self.cache_signals         = cache_signals
        self.floating_mask         = floating_mask
        self.mask_ratio_range      = mask_ratio_range
        self.min_channels          = min_channels
        self.num_patches           = window_size // patch_size
        self.exclude_patient_ids   = exclude_patient_ids or set()
        if include_channels is None:
            self.include_channels = tuple(CHANNELS_ORDER)
        else:
            self.include_channels = tuple(include_channels)
            unknown = set(self.include_channels) - set(CHANNELS_ORDER)
            if unknown:
                raise ValueError(
                    f"Unknown include_channels: {sorted(unknown)}; "
                    f"valid choices: {CHANNELS_ORDER}"
                )
            if not self.include_channels:
                raise ValueError("include_channels must not be empty")

        self._patient_ids = []
        self._index       = []   # lazy: (file_path_str, row_idx)

        # cache mode: parallel lists indexed by sample
        self._signals_cache    = []   # list of np.ndarray (C_present, L)
        self._channel_ids_cache = []  # list of np.ndarray (C_present,) int

        mode_str = "CACHED" if cache_signals else "LAZY"
        mask_str = (f"FLOATING ({mask_ratio_range[0]:.0%}–{mask_ratio_range[1]:.0%})"
                    if floating_mask else "FIXED")
        logging.info(
            f"[MultiChannelDataset] Building index for {len(parquet_paths)} parquet files "
            f"| mode: {mode_str} | mask: {mask_str} | channels: {self.include_channels}"
        )

        skipped_flat     = 0
        skipped_nochan   = 0
        skipped_excluded = 0
        channel_counts   = {ch: 0 for ch in CHANNELS_ORDER}

        for p in parquet_paths:
            try:
                with pa.OSFile(str(p), "rb") as _pf:
                        df = pq.read_table(_pf).to_pandas()
                df = normalize_schema(df)
                # TRU-FM v01 uses privacy-preserving ``case_hash`` rather
                # than the legacy ``patient_id`` field.  Treat either as the
                # grouping identifier so pretraining validation is case
                # disjoint for both schemas.
                patient_id_column = 'patient_id' if 'patient_id' in df.columns else (
                    'case_hash' if 'case_hash' in df.columns else None
                )

                for row_idx, row in df.iterrows():
                    if (self.exclude_patient_ids and patient_id_column and
                            str(row[patient_id_column]) in self.exclude_patient_ids):
                        skipped_excluded += 1
                        continue

                    # Collect all non-flat available channels
                    present_channels = []
                    present_signals  = []

                    for ch in self.include_channels:
                        if ch not in df.columns:
                            continue
                        x = row[ch]
                        if x is None:
                            continue
                        arr = np.array(x, dtype=np.float32) if not isinstance(x, np.ndarray) else x
                        if len(arr) < window_size:
                            continue
                        arr = arr[:window_size]
                        if arr.std() < flat_signal_threshold:
                            skipped_flat += 1
                            continue
                        present_channels.append(CHANNEL_TO_IDX[ch])
                        present_signals.append(arr)

                    if len(present_channels) < min_channels:
                        skipped_nochan += 1
                        continue

                    for ch_idx in present_channels:
                        channel_counts[CHANNELS_ORDER[ch_idx]] += 1

                    self._patient_ids.append(str(row[patient_id_column]) if patient_id_column else '')

                    if cache_signals:
                        sigs = np.stack(present_signals, axis=0)  # (C_present, L)
                        self._signals_cache.append(np.nan_to_num(sigs))
                        self._channel_ids_cache.append(np.array(present_channels, dtype=np.int64))
                    else:
                        self._index.append((str(p), int(row_idx)))

            except Exception as e:
                logging.warning(f"[MultiChannelDataset] Could not index {p}: {e} — skipping.")

        n_valid = len(self._signals_cache) if cache_signals else len(self._index)
        logging.info(
            f"[MultiChannelDataset] Indexed {n_valid} rows "
            f"(skipped {skipped_flat} flat, {skipped_nochan} no-channel, "
            f"{skipped_excluded} excluded)"
        )
        logging.info(f"[MultiChannelDataset] Channel availability: {channel_counts}")

        if cache_signals:
            total_gb = sum(s.nbytes for s in self._signals_cache) / 1e9
            logging.info(f"[MultiChannelDataset] Signal cache in RAM: ~{total_gb:.1f} GB")

    def __len__(self) -> int:
        return len(self._signals_cache) if self.cache_signals else len(self._index)

    def __getitem__(self, idx: int):
        if self.cache_signals:
            return self._getitem_cached(idx)
        return self._getitem_lazy(idx)

    def _getitem_cached(self, idx: int):
        sigs       = self._signals_cache[idx].copy()    # (C_present, L)
        ch_ids     = self._channel_ids_cache[idx].copy()
        return self._process(sigs, ch_ids)

    def _getitem_lazy(self, idx: int):
        file_path, row_idx = self._index[idx]
        try:
            with pa.OSFile(str(file_path), "rb") as _pf:
                df = pq.read_table(_pf).to_pandas()
            df  = normalize_schema(df)
            row = df.iloc[row_idx]
        except Exception as e:
            logging.warning(f"[MultiChannelDataset] Failed to read {file_path} row {row_idx}: {e}")
            return self._empty_sample()

        present_channels = []
        present_signals  = []
        for ch in self.include_channels:
            if ch not in df.columns:
                continue
            x = row[ch]
            if x is None:
                continue
            arr = np.array(x, dtype=np.float32) if not isinstance(x, np.ndarray) else x
            if len(arr) < self.window_size:
                continue
            arr = arr[:self.window_size]
            if arr.std() < self.flat_signal_threshold:
                continue
            present_channels.append(CHANNEL_TO_IDX[ch])
            present_signals.append(arr)

        if not present_channels:
            return self._empty_sample()

        sigs   = np.stack(present_signals, axis=0)
        ch_ids = np.array(present_channels, dtype=np.int64)
        return self._process(np.nan_to_num(sigs), ch_ids)

    def _process(self, sigs: np.ndarray, ch_ids: np.ndarray):
        """
        Z-score normalize each channel independently.
        Generate floating mask per channel.

        Returns:
            signals      : (C, L)  float32 tensor
            channel_ids  : (C,)    int64 tensor
            masks        : (C, L)  bool tensor
            channel_mask : (C,)    bool tensor (all True)
        """
        C, L = sigs.shape
        norm_sigs = np.zeros_like(sigs)
        for c in range(C):
            std = np.nanstd(sigs[c])
            norm_sigs[c] = (sigs[c] - np.nanmean(sigs[c])) / (std if std > 1e-6 else 1.0)

        # Generate mask per channel
        masks = np.zeros((C, L), dtype=bool)
        for c in range(C):
            if self.floating_mask:
                ratio    = np.random.uniform(*self.mask_ratio_range)
                n_masked = max(1, int(self.num_patches * ratio))
                patch_idx = np.random.choice(self.num_patches, n_masked, replace=False)
                for p in patch_idx:
                    masks[c, p * self.patch_size:(p + 1) * self.patch_size] = True
            # else: all False (no masking from parquet — use floating_mask=True)

        # Zero out masked positions in input
        inp = norm_sigs.copy()
        inp[masks] = 0.0

        return (
            torch.from_numpy(inp).float(),                              # (C, L)
            torch.from_numpy(norm_sigs.copy()).float(),                 # (C, L) targets
            torch.from_numpy(masks),                                    # (C, L) bool
            torch.from_numpy(ch_ids),                                   # (C,) int64
            torch.ones(C, dtype=torch.bool),                            # (C,) channel_mask
        )

    def _empty_sample(self):
        """Fallback for corrupted rows — returns single zero ECG2w channel."""
        L = self.window_size
        return (
            torch.zeros(1, L),
            torch.zeros(1, L),
            torch.zeros(1, L, dtype=torch.bool),
            torch.tensor([1], dtype=torch.int64),   # ECG2w
            torch.ones(1, dtype=torch.bool),
        )


def multichannel_collate_fn(batch, canonical_channels=None):
    """
    Custom collate for variable-length channel dimension.
    Pads to max channels in batch.

    Returns:
        signals      : (B, C_max, L)
        targets      : (B, C_max, L)
        masks        : (B, C_max, L)
        channel_ids  : (B, C_max)
        channel_mask : (B, C_max)  — True where channel is valid
    """
    if canonical_channels is not None:
        canonical_ids = [CHANNEL_TO_IDX[ch] for ch in canonical_channels]
        if not canonical_ids or len(set(canonical_ids)) != len(canonical_ids):
            raise ValueError("canonical_channels must contain distinct channel names")
        slots = {ch_id: slot for slot, ch_id in enumerate(canonical_ids)}
        L = batch[0][0].shape[1]
        shape = (len(batch), len(canonical_ids), L)
        signals = torch.zeros(shape)
        targets = torch.zeros(shape)
        masks = torch.zeros(shape, dtype=torch.bool)
        ids = torch.tensor(canonical_ids, dtype=torch.int64).expand(len(batch), -1).clone()
        present = torch.zeros(shape[:2], dtype=torch.bool)
        for row, (sig, tgt, msk, ch_ids, ch_mask) in enumerate(batch):
            for source, ch_id in enumerate(ch_ids.tolist()):
                if ch_id not in slots:
                    raise ValueError(f"Channel ID {ch_id} is outside canonical_channels")
                slot = slots[ch_id]
                if ch_mask[source]:
                    signals[row, slot] = sig[source]
                    targets[row, slot] = tgt[source]
                    masks[row, slot] = msk[source]
                    present[row, slot] = True
        return signals, targets, masks, ids, present

    max_c = max(b[0].shape[0] for b in batch)
    L     = batch[0][0].shape[1]

    signals_out     = torch.zeros(len(batch), max_c, L)
    targets_out     = torch.zeros(len(batch), max_c, L)
    masks_out       = torch.zeros(len(batch), max_c, L, dtype=torch.bool)
    ch_ids_out      = torch.zeros(len(batch), max_c, dtype=torch.int64)
    ch_mask_out     = torch.zeros(len(batch), max_c, dtype=torch.bool)

    for i, (sig, tgt, msk, ch_ids, ch_mask) in enumerate(batch):
        c = sig.shape[0]
        signals_out[i, :c]  = sig
        targets_out[i, :c]  = tgt
        masks_out[i, :c]    = msk
        ch_ids_out[i, :c]   = ch_ids
        ch_mask_out[i, :c]  = ch_mask

    return signals_out, targets_out, masks_out, ch_ids_out, ch_mask_out


# =============================================================================
# PairedMultiChannelDataset — true same-patient positive pairs for CMSC
# =============================================================================

class PairedMultiChannelDataset(Dataset):
    """
    Paired dataset for CMSC contrastive pretraining.

    Groups windows by (patient_id, alarm_time) so that each group contains
    multiple shift_minutes for the same physiological event. Each __getitem__
    samples two windows from the same group as a genuine positive pair.

    Fallback: groups with only one window use two independent random masks
    of the same signal (augmentation-based positive pair — still valid for
    contrastive learning, just easier than cross-shift pairs).

    Args:
        parquet_paths        : list of parquet file paths
        window_size          : signal length (default 1024)
        patch_size           : patch size for mask generation (default 8)
        flat_signal_threshold: std threshold to skip flat/dead signals
        floating_mask        : generate fresh random mask per __getitem__
        mask_ratio_range     : (min, max) mask ratio
        min_channels         : minimum channels required per row (default 1)
        exclude_patient_ids  : set of patient_id strings to drop (e.g. Track A's
                               finetune_val/finetune_test patients, for subject-disjoint
                               pretraining)
    """

    def __init__(self, parquet_paths, window_size: int = 1024, patch_size: int = 8,
                 flat_signal_threshold: float = FLAT_STD_THRESHOLD,
                 floating_mask: bool = True,
                 mask_ratio_range: tuple = (0.10, 0.25),
                 min_channels: int = 1,
                 exclude_patient_ids: set = None):

        self.window_size            = window_size
        self.patch_size             = patch_size
        self.flat_signal_threshold  = flat_signal_threshold
        self.floating_mask          = floating_mask
        self.mask_ratio_range       = mask_ratio_range
        self.min_channels           = min_channels
        self.num_patches            = window_size // patch_size
        self.exclude_patient_ids    = exclude_patient_ids or set()

        # Each entry: (sigs np.ndarray C×L, ch_ids np.ndarray C)
        self._samples: list[tuple[np.ndarray, np.ndarray]] = []

        # Maps group_key → list of sample indices in self._samples
        # group_key = (patient_id_str, alarm_time_str)
        self._groups: dict[tuple, list[int]] = {}

        # List of group keys in stable order — defines __len__ and __getitem__
        self._group_list: list[tuple] = []

        logging.info(
            f"[PairedDataset] Building paired index for {len(parquet_paths)} parquet files"
        )

        skipped_flat     = 0
        skipped_nochan   = 0
        skipped_excluded = 0

        for p in parquet_paths:
            try:
                with pa.OSFile(str(p), "rb") as _pf:
                    df = pq.read_table(_pf).to_pandas()
                df = normalize_schema(df)

                has_pid   = 'patient_id'  in df.columns
                has_alarm = 'alarm_time'  in df.columns

                for row_idx, row in df.iterrows():
                    if self.exclude_patient_ids and has_pid and str(row['patient_id']) in self.exclude_patient_ids:
                        skipped_excluded += 1
                        continue

                    present_channels = []
                    present_signals  = []

                    for ch in CHANNELS_ORDER:
                        if ch not in df.columns:
                            continue
                        x = row[ch]
                        if x is None:
                            continue
                        arr = np.array(x, dtype=np.float32) if not isinstance(x, np.ndarray) else x
                        if len(arr) < window_size:
                            continue
                        arr = arr[:window_size]
                        if arr.std() < flat_signal_threshold:
                            skipped_flat += 1
                            continue
                        present_channels.append(CHANNEL_TO_IDX[ch])
                        present_signals.append(arr)

                    if len(present_channels) < min_channels:
                        skipped_nochan += 1
                        continue

                    sigs   = np.nan_to_num(np.stack(present_signals, axis=0))
                    ch_ids = np.array(present_channels, dtype=np.int64)

                    sample_idx = len(self._samples)
                    self._samples.append((sigs, ch_ids))

                    # Build group key
                    pid   = str(row['patient_id'])   if has_pid   else 'unk'
                    atime = str(row['alarm_time'])    if has_alarm else 'unk'
                    key   = (pid, atime)

                    if key not in self._groups:
                        self._groups[key] = []
                        self._group_list.append(key)
                    self._groups[key].append(sample_idx)

            except Exception as e:
                logging.warning(f"[PairedDataset] Could not index {p}: {e} — skipping.")

        n_groups  = len(self._group_list)
        n_samples = len(self._samples)
        multi     = sum(1 for g in self._groups.values() if len(g) > 1)
        logging.info(
            f"[PairedDataset] {n_samples:,} windows → {n_groups:,} groups "
            f"({multi:,} with ≥2 shifts, {n_groups - multi:,} single-window fallback) | "
            f"skipped: {skipped_flat} flat, {skipped_nochan} no-channel, {skipped_excluded} excluded"
        )

    def __len__(self) -> int:
        return len(self._group_list)

    def __getitem__(self, idx: int):
        key     = self._group_list[idx]
        members = self._groups[key]

        if len(members) >= 2:
            # True positive pair: two different shift_minutes for the same event
            i_a, i_b = np.random.choice(len(members), size=2, replace=False)
            idx_a, idx_b = members[i_a], members[i_b]
            sigs_a, ch_ids_a = self._samples[idx_a]
            sigs_b, ch_ids_b = self._samples[idx_b]
            sample_a = self._process(sigs_a.copy(), ch_ids_a.copy())
            sample_b = self._process(sigs_b.copy(), ch_ids_b.copy())
        else:
            # Fallback: same signal, two independent random masks
            sigs, ch_ids = self._samples[members[0]]
            sample_a = self._process(sigs.copy(), ch_ids.copy())
            sample_b = self._process(sigs.copy(), ch_ids.copy())

        return sample_a, sample_b

    def _process(self, sigs: np.ndarray, ch_ids: np.ndarray):
        """Z-score normalize + generate floating mask. Same as MultiChannelParquetDataset."""
        C, L = sigs.shape
        norm_sigs = np.zeros_like(sigs)
        for c in range(C):
            std = np.nanstd(sigs[c])
            norm_sigs[c] = (sigs[c] - np.nanmean(sigs[c])) / (std if std > 1e-6 else 1.0)

        masks = np.zeros((C, L), dtype=bool)
        for c in range(C):
            if self.floating_mask:
                ratio     = np.random.uniform(*self.mask_ratio_range)
                n_masked  = max(1, int(self.num_patches * ratio))
                patch_idx = np.random.choice(self.num_patches, n_masked, replace=False)
                for p in patch_idx:
                    masks[c, p * self.patch_size:(p + 1) * self.patch_size] = True

        inp = norm_sigs.copy()
        inp[masks] = 0.0

        return (
            torch.from_numpy(inp).float(),           # (C, L) masked input
            torch.from_numpy(norm_sigs).float(),     # (C, L) reconstruction target
            torch.from_numpy(masks),                 # (C, L) bool
            torch.from_numpy(ch_ids),                # (C,) int64
            torch.ones(C, dtype=torch.bool),         # (C,) channel_mask
        )


def _collate_one(batch_half: list, max_c: int, L: int):
    """Helper: collate a list of single samples into padded tensors."""
    B = len(batch_half)
    signals_out  = torch.zeros(B, max_c, L)
    targets_out  = torch.zeros(B, max_c, L)
    masks_out    = torch.zeros(B, max_c, L, dtype=torch.bool)
    ch_ids_out   = torch.zeros(B, max_c, dtype=torch.int64)
    ch_mask_out  = torch.zeros(B, max_c, dtype=torch.bool)

    for i, (sig, tgt, msk, ch_ids, ch_mask) in enumerate(batch_half):
        c = sig.shape[0]
        signals_out[i, :c] = sig
        targets_out[i, :c] = tgt
        masks_out[i, :c]   = msk
        ch_ids_out[i, :c]  = ch_ids
        ch_mask_out[i, :c] = ch_mask

    return signals_out, targets_out, masks_out, ch_ids_out, ch_mask_out


def paired_collate_fn(batch):
    """
    Collate for PairedMultiChannelDataset.
    Each item is (sample_a, sample_b). Returns two parallel padded batches.

    Returns:
        sig_a, tgt_a, msk_a, ch_ids_a, ch_mask_a  : (B, C_max, L) tensors — view A
        sig_b, tgt_b, msk_b, ch_ids_b, ch_mask_b  : (B, C_max, L) tensors — view B
    """
    samples_a = [item[0] for item in batch]
    samples_b = [item[1] for item in batch]

    # Max channels across both views
    max_c = max(
        max(s[0].shape[0] for s in samples_a),
        max(s[0].shape[0] for s in samples_b),
    )
    L = samples_a[0][0].shape[1]

    batch_a = _collate_one(samples_a, max_c, L)
    batch_b = _collate_one(samples_b, max_c, L)

    return batch_a, batch_b
