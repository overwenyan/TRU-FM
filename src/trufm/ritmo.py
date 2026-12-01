"""Canonical RITMO life-saving-intervention task definitions.

All times in this module are elapsed seconds from hospital admission.  The
prediction time is always named ``t``.  Event times are never used as the
anchor for an input window.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, floor
from typing import Iterable, Mapping

import numpy as np


LSI_CATEGORIES = (
    "invasive_airway",
    "blood_products",
    "chest_decompression",
    "surgery",
    "vaso_cardioactive_medication",
)
N_LSI_CATEGORIES = len(LSI_CATEGORIES)

TRUFM_CHANNELS = ("ECG2w", "PPGw")
TRUFM_SAMPLE_RATE_HZ = 240.0
TRUFM_SEGMENT_SAMPLES = 1_024
TRUFM_SEGMENT_SECONDS = TRUFM_SEGMENT_SAMPLES / TRUFM_SAMPLE_RATE_HZ


@dataclass(frozen=True)
class Stage1Config:
    """Fixed-window (first-look) task parameters."""

    input_seconds: float = 5 * 60
    prediction_end_seconds: float = 4 * 60 * 60
    temporal_bin_seconds: float = 15 * 60

    @property
    def encoder_segments(self) -> int:
        return floor(self.input_seconds / TRUFM_SEGMENT_SECONDS)

    @property
    def temporal_bins(self) -> int:
        return ceil(
            (self.prediction_end_seconds - self.input_seconds)
            / self.temporal_bin_seconds
        )


@dataclass(frozen=True)
class Stage2Config:
    """Sliding-window (continuous-alert) task parameters."""

    input_seconds: float = 30.0
    prediction_seconds: float = 15 * 60
    prediction_step_seconds: float = 30.0
    evaluation_step_seconds: float = 5 * 60
    exclusion_lookback_seconds: float = 15 * 60
    prediction_end_seconds: float = 4 * 60 * 60

    @property
    def encoder_segments(self) -> int:
        return floor(self.input_seconds / TRUFM_SEGMENT_SECONDS)


@dataclass(frozen=True)
class Stage1Target:
    """One case's five occurrence labels and earliest temporal-bin labels.

    ``temporal_bin`` is -1 when the corresponding LSI does not occur in the
    prediction interval.  Bins start immediately after the five-minute input;
    the final bin is shorter because 235 minutes is not divisible by 15.
    """

    occurrence: np.ndarray
    temporal_bin: np.ndarray

    @property
    def temporal_mask(self) -> np.ndarray:
        return self.temporal_bin >= 0


@dataclass(frozen=True)
class Stage2Target:
    """One prediction time's labels and per-LSI scoring eligibility mask."""

    occurrence: np.ndarray
    eligible: np.ndarray


EventTimes = Mapping[str, Iterable[float]]


def _validated_events(event_times: EventTimes) -> dict[str, np.ndarray]:
    unknown = set(event_times) - set(LSI_CATEGORIES)
    if unknown:
        raise ValueError(f"Unknown LSI categories: {sorted(unknown)}")

    result: dict[str, np.ndarray] = {}
    for label in LSI_CATEGORIES:
        values = np.asarray(list(event_times.get(label, ())), dtype=np.float64)
        if values.ndim != 1 or not np.all(np.isfinite(values)):
            raise ValueError(f"Event times for {label!r} must be finite scalars")
        result[label] = np.sort(values)
    return result


def encoder_segment_bounds(
    window_start_seconds: float,
    window_end_seconds: float,
) -> list[tuple[float, float]]:
    """Return full, non-overlapping 1,024-sample segments in an input window."""

    if window_end_seconds <= window_start_seconds:
        raise ValueError("window_end_seconds must be after window_start_seconds")
    count = floor(
        (window_end_seconds - window_start_seconds) / TRUFM_SEGMENT_SECONDS
    )
    return [
        (
            window_start_seconds + index * TRUFM_SEGMENT_SECONDS,
            window_start_seconds + (index + 1) * TRUFM_SEGMENT_SECONDS,
        )
        for index in range(count)
    ]


def build_stage1_target(
    event_times: EventTimes,
    config: Stage1Config = Stage1Config(),
) -> Stage1Target:
    """Build targets for events in ``(5 minutes, 4 hours]``.

    An event exactly at the end of a 15-minute bin belongs to that bin.  If an
    LSI occurs more than once, temporal localization uses its earliest event in
    the prediction interval.
    """

    events = _validated_events(event_times)
    occurrence = np.zeros(N_LSI_CATEGORIES, dtype=np.float32)
    temporal_bin = np.full(N_LSI_CATEGORIES, -1, dtype=np.int64)

    for index, label in enumerate(LSI_CATEGORIES):
        candidates = events[label][
            (events[label] > config.input_seconds)
            & (events[label] <= config.prediction_end_seconds)
        ]
        if candidates.size == 0:
            continue
        occurrence[index] = 1.0
        delta = float(candidates[0] - config.input_seconds)
        temporal_bin[index] = min(
            ceil(delta / config.temporal_bin_seconds) - 1,
            config.temporal_bins - 1,
        )

    return Stage1Target(occurrence=occurrence, temporal_bin=temporal_bin)


def stage2_prediction_times(
    case_end_seconds: float,
    config: Stage2Config = Stage2Config(),
) -> np.ndarray:
    """Return every 30-second prediction time through case end or four hours."""

    stop = min(float(case_end_seconds), config.prediction_end_seconds)
    if stop < config.input_seconds:
        return np.empty(0, dtype=np.float64)
    count = floor(
        (stop - config.input_seconds + 1e-9) / config.prediction_step_seconds
    ) + 1
    return config.input_seconds + (
        np.arange(count, dtype=np.float64) * config.prediction_step_seconds
    )


def stage2_evaluation_times(
    case_end_seconds: float,
    config: Stage2Config = Stage2Config(),
) -> np.ndarray:
    """Return the first two prediction times and subsequent five-minute times."""

    times = stage2_prediction_times(case_end_seconds, config)
    second_prediction = config.input_seconds + config.prediction_step_seconds
    first_two = times <= (second_prediction + 1e-9)
    five_minute = np.isclose(
        np.remainder(times, config.evaluation_step_seconds), 0.0, atol=1e-9
    )
    return times[first_two | five_minute]


def stage2_input_bounds(
    t: float,
    config: Stage2Config = Stage2Config(),
) -> tuple[float, float]:
    """Return the input interval ``[t-30 seconds, t]``."""

    t = float(t)
    if t < config.input_seconds or t > config.prediction_end_seconds:
        raise ValueError("t must permit a full input and be no later than four hours")
    return t - config.input_seconds, t


def build_stage2_target(
    t: float,
    event_times: EventTimes,
    config: Stage2Config = Stage2Config(),
) -> Stage2Target:
    """Build ``y[t, l]`` and the preceding-event exclusion mask.

    The input is ``[t-30 s, t]`` and the positive target interval is
    ``(t, t+15 min]``.  A category is ineligible for scoring when the same LSI
    occurred in ``(t-15 min, t]``.  Other categories remain eligible.
    """

    t = float(t)
    if t < config.input_seconds or t > config.prediction_end_seconds:
        raise ValueError("t must permit a full input and be no later than four hours")

    events = _validated_events(event_times)
    occurrence = np.zeros(N_LSI_CATEGORIES, dtype=np.float32)
    eligible = np.ones(N_LSI_CATEGORIES, dtype=bool)

    for index, label in enumerate(LSI_CATEGORIES):
        label_events = events[label]
        occurrence[index] = bool(
            np.any(
                (label_events > t)
                & (label_events <= t + config.prediction_seconds)
            )
        )
        eligible[index] = not np.any(
            (label_events > t - config.exclusion_lookback_seconds)
            & (label_events <= t)
        )

    return Stage2Target(occurrence=occurrence, eligible=eligible)


def stage2_time_stratum(t: float) -> str:
    """Map a prediction time to the four specified admission-time strata."""

    t = float(t)
    if 0 <= t < 30 * 60:
        return "0-30m"
    if 30 * 60 <= t < 60 * 60:
        return "30-60m"
    if 60 * 60 <= t < 2 * 60 * 60:
        return "1-2h"
    if 2 * 60 * 60 <= t <= 4 * 60 * 60:
        return "2-4h"
    raise ValueError("t is outside the 0-4 hour evaluation interval")
