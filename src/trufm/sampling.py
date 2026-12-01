from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from .mat_reader import MATLAB_DAY_SEC


@dataclass(frozen=True)
class SelectedStart:
    start_mat: float
    offset_sec: float
    is_first_hour: bool
    selection_rank: int


def stable_seed(global_seed: int, key: str) -> int:
    digest = hashlib.sha256(f"{global_seed}|{key}".encode()).digest()
    return int.from_bytes(digest[:8], "little") % (2**32)


def stable_hash(prefix: str, value: str, length: int = 20) -> str:
    return prefix + hashlib.sha256(value.encode("utf-8", errors="replace")).hexdigest()[:length]


def _capacity(intervals: list[tuple[float, float]], spacing_sec: float) -> int:
    spacing_days = spacing_sec / MATLAB_DAY_SEC
    return sum(max(1, int(np.floor((end - start) / spacing_days)) + 1) for start, end in intervals)


def _random_candidates(intervals: list[tuple[float, float]], rng: np.random.Generator, count: int) -> list[float]:
    if not intervals or count <= 0:
        return []
    widths = np.array([max(0.0, b - a) for a, b in intervals], dtype=float)
    probs = widths / widths.sum() if widths.sum() else np.full(len(intervals), 1 / len(intervals))
    chosen = rng.choice(len(intervals), size=count, replace=True, p=probs)
    return [float(rng.uniform(*intervals[i])) if intervals[i][1] > intervals[i][0] else intervals[i][0] for i in chosen]


def _greedy(candidates: list[float], selected: list[float], target: int, spacing_sec: float) -> list[float]:
    spacing_days = spacing_sec / MATLAB_DAY_SEC
    out = list(selected)
    if len(out) >= target:
        return out
    for candidate in candidates:
        if all(abs(candidate - other) + 1e-12 >= spacing_days for other in out):
            out.append(candidate)
            if len(out) >= target:
                break
    return out


def select_segment_starts(
    intervals: list[tuple[float, float]],
    minimum_spacing_sec: float,
    max_segments: int,
    first_hour_sec: float,
    first_hour_fraction: float,
    seed: int,
) -> list[SelectedStart]:
    if not intervals or max_segments <= 0:
        return []
    origin = min(start for start, _ in intervals)
    boundary = origin + first_hour_sec / MATLAB_DAY_SEC
    early, late = [], []
    for start, end in intervals:
        if start <= min(end, boundary): early.append((start, min(end, boundary)))
        if end > max(start, boundary): late.append((max(start, boundary), end))
    total_target = min(max_segments, _capacity(intervals, minimum_spacing_sec))
    early_target = min(_capacity(early, minimum_spacing_sec), int(round(total_target * first_hour_fraction)))
    late_target = min(_capacity(late, minimum_spacing_sec), total_target - early_target)
    # Reassign quota when either pool lacks capacity.
    early_target = min(_capacity(early, minimum_spacing_sec), total_target - late_target)
    rng = np.random.default_rng(seed)
    selected: list[float] = []
    early_candidates = _random_candidates(early, rng, max(100, early_target * 200))
    rng.shuffle(early_candidates)
    selected = _greedy(early_candidates, selected, early_target, minimum_spacing_sec)
    late_goal = min(total_target, len(selected) + late_target)
    late_candidates = _random_candidates(late, rng, max(100, late_target * 200))
    rng.shuffle(late_candidates)
    selected = _greedy(late_candidates, selected, late_goal, minimum_spacing_sec)
    # Final refill from all valid intervals, still enforcing spacing globally.
    refill = _random_candidates(intervals, rng, max(200, total_target * 400))
    rng.shuffle(refill)
    selected = _greedy(refill, selected, total_target, minimum_spacing_sec)
    selected.sort()
    return [
        SelectedStart(t, (t - origin) * MATLAB_DAY_SEC, t <= boundary, rank)
        for rank, t in enumerate(selected)
    ]
