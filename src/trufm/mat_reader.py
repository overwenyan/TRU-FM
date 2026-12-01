"""Read the chunked MATLAB-v7.3 waveform layout used by VScutTRU."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np


MATLAB_DAY_SEC = 86400.0
DEFAULT_CHANNELS = ("ECG1w", "ECG2w", "ECG3w", "PPGw", "AR1w")


@dataclass(frozen=True)
class BlockInfo:
    data_key: str
    time_key: str
    times: np.ndarray
    samples_per_chunk: int
    sample_rate_hz: float

    @property
    def chunk_sec(self) -> float:
        return self.samples_per_chunk / self.sample_rate_hz


def _is_empty_dataset(dataset: h5py.Dataset) -> bool:
    return bool(dataset.attrs.get("MATLAB_empty", 0)) or dataset.size <= 2


def channel_blocks(handle: h5py.File, channel: str, expected_fs: float = 240.0) -> list[BlockInfo]:
    blocks: list[BlockInfo] = []
    for suffix in range(1, 5):
        data_key = f"{channel}_{suffix}"
        time_key = f"{channel}_time_{suffix}"
        if data_key not in handle or time_key not in handle:
            continue
        data = handle[data_key]
        time = handle[time_key]
        if _is_empty_dataset(data) or _is_empty_dataset(time) or data.ndim != 2:
            continue
        times = np.asarray(time).squeeze().astype(np.float64, copy=False)
        if times.ndim != 1 or not times.size:
            continue
        samples_per_chunk = int(data.shape[-1])
        # TRU chunks are normally 480 samples spanning two seconds.
        fs = float(expected_fs if samples_per_chunk == round(expected_fs * 2) else samples_per_chunk / 2)
        blocks.append(BlockInfo(data_key, time_key, times, samples_per_chunk, fs))
    return blocks


def channel_intervals(
    handle: h5py.File,
    channel: str,
    window_sec: float,
    expected_fs: float = 240.0,
    gap_tolerance_sec: float = 0.25,
) -> list[tuple[float, float]]:
    """Return valid start-time intervals in MATLAB datenums."""
    intervals: list[tuple[float, float]] = []
    for block in channel_blocks(handle, channel, expected_fs):
        times = block.times[np.isfinite(block.times)]
        if not times.size:
            continue
        times.sort()
        gap_limit = (block.chunk_sec + gap_tolerance_sec) / MATLAB_DAY_SEC
        breaks = np.where(np.diff(times) > gap_limit)[0]
        starts = np.r_[0, breaks + 1]
        ends = np.r_[breaks, len(times) - 1]
        for first, last in zip(starts, ends):
            coverage_start = float(times[first])
            coverage_end = float(times[last]) + block.chunk_sec / MATLAB_DAY_SEC
            latest_start = coverage_end - window_sec / MATLAB_DAY_SEC
            if latest_start >= coverage_start:
                intervals.append((coverage_start, latest_start))
    return _merge_intervals(intervals)


def _merge_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    merged: list[list[float]] = []
    for start, end in sorted(intervals):
        if not merged or start > merged[-1][1] + 0.25 / MATLAB_DAY_SEC:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return [(a, b) for a, b in merged]


def available_channels(path: Path, channels: list[str], expected_fs: float = 240.0) -> list[str]:
    with h5py.File(path, "r") as handle:
        return [ch for ch in channels if channel_blocks(handle, ch, expected_fs)]


def extract_channel(
    handle: h5py.File,
    channel: str,
    start_mat: float,
    window_samples: int,
    sample_rate_hz: float = 240.0,
) -> np.ndarray | None:
    result = np.full(window_samples, np.nan, dtype=np.float32)
    written = np.zeros(window_samples, dtype=bool)
    end_mat = start_mat + window_samples / sample_rate_hz / MATLAB_DAY_SEC
    for block in channel_blocks(handle, channel, sample_rate_hz):
        data = handle[block.data_key]
        chunk_days = block.chunk_sec / MATLAB_DAY_SEC
        indices = np.flatnonzero((block.times < end_mat) & (block.times + chunk_days > start_mat))
        for idx in indices:
            chunk = np.asarray(data[idx]).reshape(-1)
            offset = int(round((float(block.times[idx]) - start_mat) * MATLAB_DAY_SEC * sample_rate_hz))
            dst_start = max(0, offset)
            src_start = max(0, -offset)
            count = min(len(chunk) - src_start, window_samples - dst_start)
            if count > 0:
                result[dst_start:dst_start + count] = chunk[src_start:src_start + count].astype(np.float32)
                written[dst_start:dst_start + count] = True
    return result if written.any() else None
