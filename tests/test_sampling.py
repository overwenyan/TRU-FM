import numpy as np

from trufm.mat_reader import MATLAB_DAY_SEC
from trufm.sampling import select_segment_starts, stable_seed


def test_deterministic_and_spaced():
    intervals = [(738000.0, 738000.0 + 4 * 3600 / MATLAB_DAY_SEC)]
    a = select_segment_starts(intervals, 120, 20, 3600, 0.60, 42)
    b = select_segment_starts(intervals, 120, 20, 3600, 0.60, 42)
    assert a == b
    assert len(a) == 20
    assert min(np.diff([x.start_mat for x in a])) * MATLAB_DAY_SEC >= 120 - 1e-5
    assert sum(x.is_first_hour for x in a) >= 10


def test_short_recording_respects_capacity():
    intervals = [(1.0, 1.0 + 250 / MATLAB_DAY_SEC)]
    starts = select_segment_starts(intervals, 120, 20, 3600, 0.60, 7)
    assert len(starts) <= 3


def test_stable_seed():
    assert stable_seed(42, "case") == stable_seed(42, "case")
    assert stable_seed(42, "case") != stable_seed(43, "case")
