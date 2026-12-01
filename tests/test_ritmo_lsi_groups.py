import pandas as pd

from trufm.ritmo_lsi_groups import (
    GROUP_COLUMNS,
    build_case_level_labels,
    build_fixed_window_future_labels,
    stratified_case_splits,
)


def test_case_level_labels_keep_controls_and_filter_to_inhospital_events():
    events = pd.DataFrame(
        {
            "studyid": ["case-a", "case-a", "case-b", "outside"],
            "lsi_group": [
                "Airway & Respiration",
                "Blood Products ",
                "Blood Products",
                "CPR",
            ],
            "In_hospital": [True, False, "1", True],
        }
    )
    labels = build_case_level_labels(["case-a", "case-b", "case-c"], events)
    airway = GROUP_COLUMNS["Airway & Respiration"]
    blood = GROUP_COLUMNS["Blood Products"]
    assert labels["studyid"].tolist() == ["case-a", "case-b", "case-c"]
    assert labels[airway].tolist() == [1, 0, 0]
    assert labels[blood].tolist() == [0, 1, 0]
    assert labels["any_inhospital_lsi"].tolist() == [1, 1, 0]


def test_stratified_splits_are_deterministic_and_exhaustive():
    rows = []
    for index in range(30):
        row = {"case_hash": f"case-{index}"}
        for group_index, column in enumerate(GROUP_COLUMNS.values()):
            row[column] = int(index % (group_index + 2) == 0)
        rows.append(row)
    labels = pd.DataFrame(rows)
    first = stratified_case_splits(labels, seed=7, trials=50)
    second = stratified_case_splits(labels, seed=7, trials=50)
    assert first.equals(second)
    assert set(first) == {"train", "val", "test"}
    assert len(first) == len(labels)


def test_fixed_window_labels_exclude_events_during_or_before_input():
    anchors = pd.DataFrame({
        "studyid": ["case-a", "case-b"], "case_hash": ["a", "b"],
        "input_start": ["2023-01-01 00:00", "2023-01-01 00:00"],
        "input_end": ["2023-01-01 00:05", "2023-01-01 00:05"],
    })
    events = pd.DataFrame({
        "studyid": ["case-a", "case-a", "case-a", "case-b"],
        "lsi_group": ["Blood Products", "Blood Products", "CPR", "CPR"],
        "timestamp": ["2023-01-01 00:04", "2023-01-01 00:06", "2023-01-01 04:01", "2023-01-01 00:06"],
        "In_hospital": [1, 1, 1, 0],
    })
    labels = build_fixed_window_future_labels(anchors, events)
    assert labels[GROUP_COLUMNS["Blood Products"]].tolist() == [1, 0]
    assert labels[GROUP_COLUMNS["CPR"]].tolist() == [0, 0]
