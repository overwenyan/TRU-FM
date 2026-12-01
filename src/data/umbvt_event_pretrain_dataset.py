"""
src/data/umbvt_event_pretrain_dataset.py

Lazy crop dataset for self-supervised MAE-style pretraining on
data/processed/parquet_output_umbvt_event_61min_v00 using precomputed
minute-grid index files from scripts/data/build_umbvt_v00_pretrain_index.py.

Each index row identifies one (parquet_file, row_idx, minute_id) crop:
    start_sample = minute_id * 60 * sample_rate
    crop = channel_signal[start_sample : start_sample + crop_len]

Design constraints:
    - Never loads the full dataset or a full shard into memory.
    - For a given (parquet_file, channel) pair, reads that column exactly
      once, decodes only the rows referenced by this dataset's index (not
      all rows in the shard), slices out just the crop windows those rows'
      index entries actually need (not the full ~878,400-sample waveform
      array), and discards everything else. Caching is bounded by total
      crop volume in the index (~1024 samples per retained window), not by
      how many full-length waveforms get touched — this is what lets the
      index scale to the full 296-shard corpus (~11GB) rather than only a
      --max_files-limited subset (full-array retention hit ~80GB at 150
      shards and would exceed typical job RAM caps at the full corpus).
    - Output tuple matches src.data.multichannel_dataset.MultiChannelParquetDataset:
      (signals, targets, masks, channel_ids, channel_mask) — compatible with
      multichannel_collate_fn and the existing Mamba1-MC training loop.

Channel order follows the canonical CHANNELS_ORDER from
src.data.multichannel_dataset: ECG1w, ECG2w, ECG3w, PPGw, AR1w.
AR1w is the arterial pressure waveform channel — distinct from ECGAVRw
(an augmented ECG limb lead), which uses a different source column and is
not part of the canonical 5-channel interface.
"""

import json
import logging
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset

from src.data.multichannel_dataset import CHANNELS_ORDER, CHANNEL_TO_IDX

FLAT_STD_THRESHOLD = 1e-4

SOURCE_COLUMN = {ch: f"waveform_{ch}" for ch in CHANNELS_ORDER}


def load_index(path) -> list[dict]:
    rows = []
    with open(path) as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


class UMBVTEventCropDataset(Dataset):
    """Minute-grid crop dataset over UMBVT v00 event-window parquet shards.

    Args:
        index_rows      : list of dicts (see build_umbvt_v00_pretrain_index.py),
                           or a path to a JSONL index file.
        channels        : list of channel names required for every crop
                           (e.g. ["ECG2w"] for smoke, or the canonical 5).
        patch_size      : patch size for floating-mask generation.
        floating_mask   : generate a fresh random mask per __getitem__.
        mask_ratio_range: (min, max) mask ratio for floating mask.
    """

    def __init__(self, index_rows, channels: list[str], patch_size: int = 8,
                 floating_mask: bool = True, mask_ratio_range: tuple = (0.10, 0.25),
                 flat_signal_threshold: float = FLAT_STD_THRESHOLD):
        if isinstance(index_rows, (str, Path)):
            index_rows = load_index(index_rows)
        self._records = index_rows
        self.channels = channels
        self.channel_ids = [CHANNEL_TO_IDX[ch] for ch in channels]
        self.patch_size = patch_size
        self.floating_mask = floating_mask
        self.mask_ratio_range = mask_ratio_range
        self.flat_signal_threshold = flat_signal_threshold

        # (parquet_path, channel) -> {row_idx: {start_sample: crop_array}}, filled
        # lazily. Only the crop windows this dataset's own index references are
        # retained — not the full decoded waveform array — bounding RAM by index
        # size rather than by how much of each shard happens to get touched.
        self._cache: dict[tuple, dict[int, dict[int, np.ndarray]]] = {}

        # Precompute, per (parquet_path, row_idx), the set of (start_sample,
        # crop_len) windows actually needed — single pass over records instead
        # of rescanning self._records for every (parquet_path, channel) key.
        self._windows_needed: dict[str, dict[int, set]] = {}
        for r in self._records:
            per_row = self._windows_needed.setdefault(r["parquet_path"], {})
            per_row.setdefault(r["row_idx"], set()).add((r["start_sample"], r["crop_len"]))

        logging.info(
            "[UMBVTEventCropDataset] %d crop entries | channels=%s",
            len(self._records), channels,
        )

    def __len__(self) -> int:
        return len(self._records)

    def _get_channel_crops(self, parquet_path: str, row_idx: int, channel: str) -> dict:
        key = (parquet_path, channel)
        if key not in self._cache:
            col_name = SOURCE_COLUMN[channel]
            table = pq.read_table(parquet_path, columns=[col_name])
            arrow_col = table.column(0)
            rows_needed = self._windows_needed.get(parquet_path, {})
            cropped: dict[int, dict[int, np.ndarray]] = {}
            for r, windows in rows_needed.items():
                value = arrow_col[r]
                if not value.is_valid:
                    continue
                full = np.asarray(value.values.to_numpy(zero_copy_only=False), dtype=np.float32)
                row_crops = {}
                for start, length in windows:
                    if len(full) >= start + length:
                        row_crops[start] = full[start:start + length].copy()
                cropped[r] = row_crops
                del full
            self._cache[key] = cropped
        return self._cache[key].get(row_idx, {})

    def __getitem__(self, idx: int):
        record = self._records[idx]
        parquet_path = record["parquet_path"]
        row_idx = record["row_idx"]
        start = record["start_sample"]
        crop_len = record["crop_len"]

        present_signals = []
        present_channel_ids = []
        for ch in self.channels:
            crops = self._get_channel_crops(parquet_path, row_idx, ch)
            crop = crops.get(start)
            if crop is None or len(crop) < crop_len:
                continue
            if not np.isfinite(crop).any():
                continue
            crop_std = np.nanstd(crop)
            if not np.isfinite(crop_std) or crop_std < self.flat_signal_threshold:
                continue
            present_signals.append(crop)
            present_channel_ids.append(CHANNEL_TO_IDX[ch])

        if not present_signals:
            return self._empty_sample(crop_len)

        sigs = np.nan_to_num(np.stack(present_signals, axis=0))
        ch_ids = np.array(present_channel_ids, dtype=np.int64)
        return self._process(sigs, ch_ids)

    def _process(self, sigs: np.ndarray, ch_ids: np.ndarray):
        """Z-score normalize + floating mask. Identical convention to
        MultiChannelParquetDataset._process (see src/data/multichannel_dataset.py)."""
        C, L = sigs.shape
        num_patches = L // self.patch_size
        norm_sigs = np.zeros_like(sigs)
        for c in range(C):
            std = np.nanstd(sigs[c])
            norm_sigs[c] = (sigs[c] - np.nanmean(sigs[c])) / (std if std > 1e-6 else 1.0)

        masks = np.zeros((C, L), dtype=bool)
        for c in range(C):
            if self.floating_mask:
                ratio = np.random.uniform(*self.mask_ratio_range)
                n_masked = max(1, int(num_patches * ratio))
                patch_idx = np.random.choice(num_patches, n_masked, replace=False)
                for p in patch_idx:
                    masks[c, p * self.patch_size:(p + 1) * self.patch_size] = True

        inp = norm_sigs.copy()
        inp[masks] = 0.0

        return (
            torch.from_numpy(inp).float(),
            torch.from_numpy(norm_sigs.copy()).float(),
            torch.from_numpy(masks),
            torch.from_numpy(ch_ids),
            torch.ones(C, dtype=torch.bool),
        )

    def _empty_sample(self, crop_len: int):
        """Fallback for a crop where all required channels failed validity/flat checks."""
        return (
            torch.zeros(1, crop_len),
            torch.zeros(1, crop_len),
            torch.zeros(1, crop_len, dtype=torch.bool),
            torch.tensor([CHANNEL_TO_IDX[self.channels[0]]], dtype=torch.int64),
            torch.ones(1, dtype=torch.bool),
        )


class UMBVTCanonicalMaskedCropDataset(Dataset):
    """Fixed 5-channel canonical-order crop dataset with missing-channel masking.

    Unlike UMBVTEventCropDataset (which drops absent channels from the token
    sequence entirely, producing variable channel counts per row), this class
    always emits all 5 canonical channels (ECG1w, ECG2w, ECG3w, PPGw, AR1w) in
    that fixed order. A channel absent from a given event row (per the index's
    `present_channel_mask`) is zero-filled; `channel_mask` marks it False so
    compute_multichannel_loss / compute_pretrain_metrics skip it entirely
    (both already select on channel_mask per channel slot — see
    src/utils/loss_manager.py::compute_multichannel_loss). No loss-function or
    model changes are needed for this masked-channel behavior.

    Index records are produced by
    scripts/data/build_umbvt_v00_pretrain_index.py --mode canonical_masked,
    and use the keys: parquet_path, row_index, start_sample, crop_len,
    channel_order, present_channel_mask.
    """

    def __init__(self, index_rows, patch_size: int = 8,
                 floating_mask: bool = True, mask_ratio_range: tuple = (0.10, 0.25),
                 flat_signal_threshold: float = FLAT_STD_THRESHOLD):
        if isinstance(index_rows, (str, Path)):
            index_rows = load_index(index_rows)
        self._records = index_rows
        self.patch_size = patch_size
        self.floating_mask = floating_mask
        self.mask_ratio_range = mask_ratio_range
        self.flat_signal_threshold = flat_signal_threshold

        # (parquet_path, channel) -> {row_index: {start_sample: crop_array}},
        # filled lazily. Only the crop windows this dataset's own index
        # references are retained — not the full decoded waveform array —
        # bounding RAM by index size rather than by how much of each shard
        # happens to get touched (previously ~154GB for the full 296-shard
        # corpus; now ~11GB, since each retained crop is ~1024 samples instead
        # of the full ~878,400-sample array, a ~14x reduction).
        self._cache: dict[tuple, dict[int, dict[int, np.ndarray]]] = {}

        # Precompute, per (parquet_path, row_index), the set of (start_sample,
        # crop_len) windows actually needed — single pass over records instead
        # of rescanning self._records for every (parquet_path, channel) key.
        self._windows_needed: dict[str, dict[int, set]] = {}
        for r in self._records:
            per_row = self._windows_needed.setdefault(r["parquet_path"], {})
            per_row.setdefault(r["row_index"], set()).add((r["start_sample"], r["crop_len"]))

        logging.info(
            "[UMBVTCanonicalMaskedCropDataset] %d crop entries | channel_order=%s",
            len(self._records), CHANNELS_ORDER,
        )

    def __len__(self) -> int:
        return len(self._records)

    def _get_channel_crops(self, parquet_path: str, row_idx: int, channel: str) -> dict:
        key = (parquet_path, channel)
        if key not in self._cache:
            col_name = SOURCE_COLUMN[channel]
            # Some shards physically drop a waveform_<channel> column entirely
            # (index builder already filters this via present_channel_mask,
            # but guard here too in case of index/shard drift).
            schema_names = set(pq.ParquetFile(parquet_path).schema_arrow.names)
            if col_name not in schema_names:
                self._cache[key] = {}
                return self._cache[key].get(row_idx, {})
            table = pq.read_table(parquet_path, columns=[col_name])
            arrow_col = table.column(0)
            rows_needed = self._windows_needed.get(parquet_path, {})
            cropped: dict[int, dict[int, np.ndarray]] = {}
            for r, windows in rows_needed.items():
                value = arrow_col[r]
                if not value.is_valid:
                    continue
                full = np.asarray(value.values.to_numpy(zero_copy_only=False), dtype=np.float32)
                row_crops = {}
                for start, length in windows:
                    if len(full) >= start + length:
                        row_crops[start] = full[start:start + length].copy()
                cropped[r] = row_crops
                del full
            self._cache[key] = cropped
        return self._cache[key].get(row_idx, {})

    def __getitem__(self, idx: int):
        record = self._records[idx]
        parquet_path = record["parquet_path"]
        row_idx = record["row_index"]
        start = record["start_sample"]
        crop_len = record["crop_len"]
        present_flags = record["present_channel_mask"]

        sigs = np.zeros((len(CHANNELS_ORDER), crop_len), dtype=np.float32)
        present_mask = np.zeros(len(CHANNELS_ORDER), dtype=bool)

        for c_idx, ch in enumerate(CHANNELS_ORDER):
            if not present_flags[c_idx]:
                continue
            crops = self._get_channel_crops(parquet_path, row_idx, ch)
            crop = crops.get(start)
            if crop is None or len(crop) < crop_len:
                continue
            if not np.isfinite(crop).any():
                continue
            crop_std = np.nanstd(crop)
            if not np.isfinite(crop_std) or crop_std < self.flat_signal_threshold:
                continue
            sigs[c_idx] = np.nan_to_num(crop)
            present_mask[c_idx] = True

        ch_ids = np.arange(len(CHANNELS_ORDER), dtype=np.int64)
        return self._process(sigs, ch_ids, present_mask)

    def _process(self, sigs: np.ndarray, ch_ids: np.ndarray, present_mask: np.ndarray):
        """Z-score normalize present channels only; missing channels stay zero.
        Floating mask is only generated over present channels — there is
        nothing to reconstruct in a zero-filled missing channel."""
        C, L = sigs.shape
        num_patches = L // self.patch_size
        norm_sigs = np.zeros_like(sigs)
        for c in range(C):
            if not present_mask[c]:
                continue
            std = np.nanstd(sigs[c])
            norm_sigs[c] = (sigs[c] - np.nanmean(sigs[c])) / (std if std > 1e-6 else 1.0)

        masks = np.zeros((C, L), dtype=bool)
        for c in range(C):
            if not present_mask[c]:
                continue
            if self.floating_mask:
                ratio = np.random.uniform(*self.mask_ratio_range)
                n_masked = max(1, int(num_patches * ratio))
                patch_idx = np.random.choice(num_patches, n_masked, replace=False)
                for p in patch_idx:
                    masks[c, p * self.patch_size:(p + 1) * self.patch_size] = True

        inp = norm_sigs.copy()
        inp[masks] = 0.0

        return (
            torch.from_numpy(inp).float(),
            torch.from_numpy(norm_sigs.copy()).float(),
            torch.from_numpy(masks),
            torch.from_numpy(ch_ids),
            torch.from_numpy(present_mask),
        )
