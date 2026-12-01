from pathlib import Path

import h5py
import numpy as np

from trufm.mat_reader import channel_intervals, extract_channel


def test_chunked_channel_roundtrip(tmp_path: Path):
    path = tmp_path / "test.mat"
    with h5py.File(path, "w") as h5:
        h5["ECG2w_1"] = np.arange(3 * 480, dtype=float).reshape(3, 480)
        h5["ECG2w_time_1"] = np.array([[738000.0, 738000.0 + 2/86400, 738000.0 + 4/86400]])
    with h5py.File(path, "r") as h5:
        intervals = channel_intervals(h5, "ECG2w", 1024/240, 240)
        signal = extract_channel(h5, "ECG2w", 738000.0, 1024, 240)
    assert len(intervals) == 1
    assert signal is not None and signal.shape == (1024,)
    assert np.isfinite(signal).all()
