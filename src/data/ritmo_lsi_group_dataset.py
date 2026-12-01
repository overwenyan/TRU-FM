"""Read case-level ECG2/PPG inputs from the read-only RITMO waveform mount."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.trufm.mat_reader import extract_channel


class RITMOLSIGroupDataset(Dataset):
    """One fixed-window waveform input and multi-hot target per case."""

    def __init__(
        self,
        manifest_path: Path,
        labels_path: Path,
        split: str,
        label_columns: list[str] | None = None,
        cache_dir: Path | None = None,
        channels: tuple[str, ...] | None = None,
    ) -> None:
        manifest = pd.read_csv(manifest_path)
        labels = pd.read_csv(labels_path)
        merged = manifest.merge(labels, on=["case_hash", "split"], validate="one_to_one")
        self.rows = merged[merged["split"].eq(split)].reset_index(drop=True)
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        if channels is None:
            stored = manifest.get("channels")
            channels = tuple(str(stored.iloc[0]).split(",")) if stored is not None else ("ECG2w", "PPGw")
        self.channels = tuple(channels)
        if not self.channels or len(set(self.channels)) != len(self.channels):
            raise ValueError("channels must be a non-empty sequence without duplicates")
        available = [column for column in labels if column.startswith("label_")]
        self.label_columns = available if label_columns is None else list(label_columns)
        unknown = set(self.label_columns) - set(available)
        if unknown:
            raise ValueError(f"unknown label columns: {sorted(unknown)}")
        if self.rows.empty:
            raise ValueError(f"no cases found for split {split!r}")

    def __len__(self) -> int:
        return len(self.rows)

    @staticmethod
    def _normalize(signal: np.ndarray, max_missing_fraction: float = 0.20) -> np.ndarray:
        """Linearly repair limited acquisition padding before normalization.

        Cleaned Phase-2 files commonly have NaN padding at the first packet.
        We permit at most 20% missing samples within a 1,024-sample encoder
        segment, interpolate internal gaps, and use nearest valid values at
        the boundaries.  Larger gaps are rejected rather than fabricated.
        """
        signal = np.asarray(signal, dtype=np.float32).copy()
        missing = ~np.isfinite(signal)
        if missing.mean() > max_missing_fraction or missing.all():
            raise RuntimeError("waveform segment exceeds missing-data threshold")
        if missing.any():
            positions = np.arange(signal.size)
            signal[missing] = np.interp(positions[missing], positions[~missing], signal[~missing])
        mean = float(np.nanmean(signal))
        std = float(np.nanstd(signal))
        return ((signal - mean) / (std if std > 1e-6 else 1.0)).astype(np.float32)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.rows.iloc[index]
        cached = self.cache_dir / f"{row.case_hash}.npz" if self.cache_dir is not None else None
        if cached is not None and cached.is_file():
            with np.load(cached) as archive:
                signals = np.asarray(archive["signals"], dtype=np.float32)
            expected = (int(row["segment_count"]), len(self.channels), int(row["segment_samples"]))
            if signals.shape != expected or not np.all(np.isfinite(signals)):
                raise RuntimeError(f"invalid cached signals for indexed case {index}")
            target = row[self.label_columns].to_numpy(dtype=np.float32)
            return torch.from_numpy(signals), torch.from_numpy(target)
        start = float(row["window_start_matlab_datenum"])
        segment_samples = int(row["segment_samples"])
        sample_rate_hz = float(row["sample_rate_hz"])
        segment_count = int(row["segment_count"])
        pieces: list[np.ndarray] = []
        with h5py.File(row["waveform_path"], "r") as handle:
            for segment in range(segment_count):
                segment_start = start + (segment * segment_samples / sample_rate_hz / 86400.0)
                channels = []
                for channel in self.channels:
                    values = extract_channel(
                        handle, channel, segment_start, segment_samples, sample_rate_hz
                    )
                    if values is None or values.size != segment_samples:
                        raise RuntimeError(f"invalid {channel} data for indexed case {index}")
                    channels.append(self._normalize(values))
                pieces.append(np.stack(channels, axis=0))
        target = row[self.label_columns].to_numpy(dtype=np.float32)
        return torch.from_numpy(np.stack(pieces, axis=0)), torch.from_numpy(target)


class RITMOLSIGroupTimingDataset(RITMOLSIGroupDataset):
    """Fixed-window inputs with occurrence and earliest-event-bin targets."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.bin_columns = ["bin_" + column.removeprefix("label_") for column in self.label_columns]
        missing = set(self.bin_columns) - set(self.rows.columns)
        if missing:
            raise ValueError(f"timing labels missing bin columns: {sorted(missing)}")

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        signals, occurrence = super().__getitem__(index)
        temporal_bin = self.rows.iloc[index][self.bin_columns].to_numpy(dtype=np.int64)
        if np.any((temporal_bin < -1) | (temporal_bin > 15)):
            raise RuntimeError(f"invalid timing bin for indexed case {index}")
        if not np.array_equal((temporal_bin >= 0).astype(np.float32), occurrence.numpy()):
            raise RuntimeError(f"occurrence and timing targets disagree for indexed case {index}")
        return signals, occurrence, torch.from_numpy(temporal_bin)


class RITMOStage2Dataset(Dataset):
    """Cached 30-second windows with masked next-15-minute LSI targets."""

    def __init__(self, cohort_dir: Path, split: str, label_columns: list[str]) -> None:
        manifest = pd.read_csv(Path(cohort_dir) / "window_manifest_private.csv")
        targets = pd.read_csv(Path(cohort_dir) / "targets.csv")
        self.rows = manifest.merge(
            targets, on=["window_hash", "case_hash", "split", "prediction_time_seconds", "time_stratum"],
            validate="one_to_one",
        )
        self.rows = self.rows[self.rows.split.eq(split)].reset_index(drop=True)
        self.label_columns = list(label_columns)
        self.eligible_columns = [f"eligible_{column.removeprefix('label_')}" for column in self.label_columns]
        missing = set(self.label_columns + self.eligible_columns) - set(self.rows)
        if missing:
            raise ValueError(f"Stage-2 targets missing columns: {sorted(missing)}")
        self.cache_dir = Path(cohort_dir) / "waveform_cache"
        cached = self.rows.window_hash.map(lambda value: (self.cache_dir / f"{value}.npz").is_file())
        self.rows = self.rows[cached].reset_index(drop=True)
        if self.rows.empty:
            raise ValueError(f"no cached Stage-2 windows for split {split!r}")
        self.channels = tuple(str(self.rows.iloc[0].channels).split(","))

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        row = self.rows.iloc[index]
        cached = self.cache_dir / f"{row.window_hash}.npz"
        if not cached.is_file():
            raise RuntimeError(f"missing Stage-2 cache for window {row.window_hash}")
        with np.load(cached) as archive:
            signals = np.asarray(archive["signals"], dtype=np.float32)
        expected = (int(row.segment_count), len(self.channels), int(row.segment_samples))
        if signals.shape != expected or not np.all(np.isfinite(signals)):
            raise RuntimeError(f"invalid Stage-2 cache for window {row.window_hash}")
        target = row[self.label_columns].to_numpy(dtype=np.float32)
        eligible = row[self.eligible_columns].to_numpy(dtype=np.float32)
        strata = {"0_30m": 0, "30_60m": 1, "1_2h": 2, "2_4h": 3}
        return torch.from_numpy(signals), torch.from_numpy(target), torch.from_numpy(eligible), strata[row.time_stratum]
