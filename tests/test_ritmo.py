import numpy as np
import pytest

from trufm.ritmo import (
    LSI_CATEGORIES,
    Stage1Config,
    Stage2Config,
    build_stage1_target,
    build_stage2_target,
    encoder_segment_bounds,
    stage2_evaluation_times,
    stage2_input_bounds,
    stage2_prediction_times,
    stage2_time_stratum,
)


def _events(**overrides):
    result = {label: [] for label in LSI_CATEGORIES}
    result.update(overrides)
    return result


def test_canonical_encoder_segment_counts():
    assert len(encoder_segment_bounds(0, 5 * 60)) == 70
    assert len(encoder_segment_bounds(100, 130)) == 7
    assert Stage1Config().temporal_bins == 16
    assert Stage2Config().prediction_seconds == 15 * 60


def test_stage1_boundaries_and_earliest_temporal_bin():
    target = build_stage1_target(
        _events(
            invasive_airway=[300, 301, 1200],
            blood_products=[1200, 1200.01],
            chest_decompression=[14_400],
            surgery=[14_400.01],
        )
    )
    np.testing.assert_array_equal(target.occurrence, [1, 1, 1, 0, 0])
    # 301 is in bin 0; 1200 is the inclusive end of bin 0; 4 h is bin 15.
    np.testing.assert_array_equal(target.temporal_bin, [0, 0, 15, -1, -1])
    np.testing.assert_array_equal(target.temporal_mask, [1, 1, 1, 0, 0])


def test_stage2_uses_prediction_time_and_category_specific_exclusion():
    target = build_stage2_target(
        1800,
        _events(
            invasive_airway=[1800, 1801],
            blood_products=[900, 2700],
            surgery=[899.9],
        ),
    )
    # Events at t are past/exclusion events; target endpoints are inclusive.
    np.testing.assert_array_equal(target.occurrence, [1, 1, 0, 0, 0])
    np.testing.assert_array_equal(target.eligible, [0, 1, 1, 1, 1])


def test_stage2_prediction_and_evaluation_schedule():
    all_times = stage2_prediction_times(620)
    np.testing.assert_array_equal(all_times[:3], [30, 60, 90])
    assert all_times[-1] == 600
    np.testing.assert_array_equal(stage2_evaluation_times(620), [30, 60, 300, 600])
    assert stage2_input_bounds(600) == (570, 600)


@pytest.mark.parametrize(
    ("t", "expected"),
    [(30, "0-30m"), (1800, "30-60m"), (3600, "1-2h"), (7200, "2-4h")],
)
def test_stage2_strata_are_left_closed(t, expected):
    assert stage2_time_stratum(t) == expected


def test_unknown_lsi_category_is_rejected():
    with pytest.raises(ValueError, match="Unknown LSI"):
        build_stage1_target({"not_an_lsi": [600]})
