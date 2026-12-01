"""Case-level RITMO in-hospital LSI-group labels.

This deliberately supports an exploratory association task, not the
time-aligned Continuous Alert task.  A case is positive for a group when it
contains at least one in-hospital event from that group, irrespective of the
event timestamp.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable

import numpy as np
import pandas as pd


LSI_GROUPS = (
    "Airway & Respiration",
    "Blood Products",
    "Bleeding Control",
    "CPR",
    "Cardiovascular Procedures",
    "Chest Decompression",
    "Damage Control Procedures",
    "Neurologic Products & Procedure",
    "Vascular Access & Monitoring",
    "Vaso/Cardioactive Medications",
)


def group_column(group: str) -> str:
    """Return a stable, filesystem-friendly binary-label column name."""

    return "label_" + "".join(
        character.lower() if character.isalnum() else "_" for character in group
    ).strip("_")


GROUP_COLUMNS = {group: group_column(group) for group in LSI_GROUPS}


def stable_case_hash(studyid: object) -> str:
    """Create a deterministic non-reversible identifier for derived files."""

    return hashlib.sha256(f"ritmo-lsi-group-v01:{studyid}".encode()).hexdigest()


def in_hospital_mask(values: pd.Series) -> pd.Series:
    """Interpret the delivered boolean/numeric/string ``In_hospital`` field."""

    if pd.api.types.is_bool_dtype(values):
        return values.fillna(False)
    normalized = values.astype(str).str.strip().str.lower()
    return normalized.isin({"1", "true", "t", "yes", "y"})


def build_case_level_labels(
    eligible_studyids: Iterable[object],
    lsi_events: pd.DataFrame,
) -> pd.DataFrame:
    """Build one multi-hot row per eligible case.

    ``eligible_studyids`` must come from the Phase-2 denominator table
    (``demo_scores.csv``), rather than from the event table, so that cases with
    no recorded in-hospital LSI become valid negative controls.
    """

    required = {"studyid", "lsi_group", "In_hospital"}
    missing = required - set(lsi_events.columns)
    if missing:
        raise ValueError(f"LSI events missing required columns: {sorted(missing)}")

    eligible = pd.Index(pd.Series(list(eligible_studyids)).dropna().unique())
    rows = pd.DataFrame({"studyid": eligible})
    rows["case_hash"] = rows["studyid"].map(stable_case_hash)

    events = lsi_events.loc[in_hospital_mask(lsi_events["In_hospital"])].copy()
    # Two delivered group names contain trailing spaces. Normalize only
    # surrounding whitespace, preserving the source taxonomy itself.
    events["lsi_group"] = events["lsi_group"].astype(str).str.strip()
    events = events[events["studyid"].isin(eligible)]
    events = events[events["lsi_group"].isin(LSI_GROUPS)]

    table = pd.crosstab(events["studyid"], events["lsi_group"]).reindex(
        index=eligible, columns=LSI_GROUPS, fill_value=0
    )
    for group, column in GROUP_COLUMNS.items():
        rows[column] = table[group].to_numpy(dtype=np.int8).clip(0, 1)
    rows["any_inhospital_lsi"] = rows[list(GROUP_COLUMNS.values())].any(axis=1).astype(np.int8)
    rows["inhospital_lsi_event_count"] = (
        events.groupby("studyid").size().reindex(eligible, fill_value=0).to_numpy(dtype=np.int16)
    )
    return rows


def build_fixed_window_future_labels(
    anchors: pd.DataFrame,
    lsi_events: pd.DataFrame,
    *,
    prediction_horizon_seconds: float = 4 * 60 * 60,
) -> pd.DataFrame:
    """Build future in-hospital LSI-group labels for fixed waveform windows.

    ``anchors`` supplies one row per case with ``studyid``, ``case_hash``,
    ``input_start`` and ``input_end`` as timezone-naive timestamps on the
    clinical clock.  An LSI is positive only when its timestamp is strictly
    after the input and no later than ``input_start + horizon``.  Thus, an
    intervention already present in the five-minute observation cannot leak
    into the target.

    This supports the in-hospital fixed-window experimental variant.  It is
    not the official pre-hospital First Look task.
    """

    required_anchor = {"studyid", "case_hash", "input_start", "input_end"}
    required_event = {"studyid", "lsi_group", "timestamp", "In_hospital"}
    missing_anchor = required_anchor - set(anchors.columns)
    missing_event = required_event - set(lsi_events.columns)
    if missing_anchor:
        raise ValueError(f"anchors missing required columns: {sorted(missing_anchor)}")
    if missing_event:
        raise ValueError(f"LSI events missing required columns: {sorted(missing_event)}")
    if prediction_horizon_seconds <= 0:
        raise ValueError("prediction_horizon_seconds must be positive")

    rows = anchors.loc[:, ["studyid", "case_hash", "input_start", "input_end"]].copy()
    rows["input_start"] = pd.to_datetime(rows["input_start"], errors="raise")
    rows["input_end"] = pd.to_datetime(rows["input_end"], errors="raise")
    if (rows["input_end"] <= rows["input_start"]).any():
        raise ValueError("each input_end must be after input_start")
    rows["prediction_end"] = rows["input_start"] + pd.to_timedelta(
        prediction_horizon_seconds, unit="s"
    )

    events = lsi_events.loc[in_hospital_mask(lsi_events["In_hospital"])].copy()
    events["lsi_group"] = events["lsi_group"].astype(str).str.strip()
    events["event_time"] = pd.to_datetime(events["timestamp"], errors="coerce")
    events = events.dropna(subset=["event_time"])
    events = events[events["lsi_group"].isin(LSI_GROUPS)]
    events = events.merge(
        rows[["studyid", "input_end", "prediction_end"]], on="studyid", how="inner"
    )
    future = events[
        (events["event_time"] > events["input_end"])
        & (events["event_time"] <= events["prediction_end"])
    ]
    table = pd.crosstab(future["studyid"], future["lsi_group"]).reindex(
        index=rows["studyid"], columns=LSI_GROUPS, fill_value=0
    )
    for group, column in GROUP_COLUMNS.items():
        rows[column] = table[group].to_numpy(dtype=np.int8).clip(0, 1)
    rows["any_future_inhospital_lsi"] = rows[list(GROUP_COLUMNS.values())].any(axis=1).astype(np.int8)
    rows["future_inhospital_lsi_event_count"] = (
        future.groupby("studyid").size().reindex(rows["studyid"], fill_value=0).to_numpy(dtype=np.int16)
    )
    return rows.drop(columns=["input_start", "input_end", "prediction_end"])


def stratified_case_splits(
    labels: pd.DataFrame,
    *,
    seed: int = 42,
    train_fraction: float = 0.70,
    val_fraction: float = 0.15,
    trials: int = 2_000,
) -> pd.Series:
    """Choose a deterministic random split with balanced multi-label counts.

    This lightweight search avoids a new dependency while ensuring that rare
    groups are represented whenever their case count makes that possible.
    """

    if not 0 < train_fraction < 1 or not 0 < val_fraction < 1 - train_fraction:
        raise ValueError("fractions must be positive and leave room for test")
    if "case_hash" not in labels:
        raise ValueError("labels must contain case_hash")
    columns = list(GROUP_COLUMNS.values())
    target = labels[columns].to_numpy(dtype=np.int64)
    n_cases = len(labels)
    n_train = round(n_cases * train_fraction)
    n_val = round(n_cases * val_fraction)
    n_test = n_cases - n_train - n_val
    sizes = np.array([n_train, n_val, n_test], dtype=np.int64)
    fractions = sizes / n_cases
    total = target.sum(axis=0)
    rng = np.random.default_rng(seed)
    best_assignment: np.ndarray | None = None
    best_score = float("inf")

    for _ in range(trials):
        permutation = rng.permutation(n_cases)
        assignment = np.empty(n_cases, dtype=np.int8)
        offset = 0
        for split_idx, size in enumerate(sizes):
            assignment[permutation[offset : offset + size]] = split_idx
            offset += size
        split_counts = np.stack([target[assignment == index].sum(axis=0) for index in range(3)])
        expected = fractions[:, None] * total[None, :]
        score = float(np.abs(split_counts - expected).sum())
        # A class with at least three cases should appear in all splits.
        score += float(1000 * ((split_counts == 0) & (total[None, :] >= 3)).sum())
        if score < best_score:
            best_score = score
            best_assignment = assignment.copy()
    assert best_assignment is not None
    names = np.array(["train", "val", "test"], dtype=object)
    return pd.Series(names[best_assignment], index=labels.index, name="split")
