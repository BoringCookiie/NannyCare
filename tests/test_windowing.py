import pandas as pd
import pytest

from nannycare.config import processed_dir
from nannycare.contract import spec_from_contract
from nannycare.data.windowing import compute_window_bounds


def test_window_bounds_basic():
    w = compute_window_bounds(24, 16, 4)
    assert w == [(0, 16), (4, 20), (8, 24)]
    for s, e in w:
        assert 0 <= s < e <= 24 and e - s == 16


def test_stride_and_no_partial_window():
    w = compute_window_bounds(100, 16, 4)
    assert all(b[0] - a[0] == 4 for a, b in zip(w, w[1:]))
    assert w[-1][1] <= 100 and w[-1][1] + 4 > 100 - 0 and len(w) == (100 - 16) // 4 + 1


def test_too_short_video_gives_no_window():
    assert compute_window_bounds(10, 16, 4) == []
    assert compute_window_bounds(16, 16, 4) == [(0, 16)]


def test_invalid_params():
    with pytest.raises(ValueError):
        compute_window_bounds(30, 0, 4)


def test_manifest_windows_conform_to_contract(pipeline_env):
    cfg, contract, _ = pipeline_env
    spec = spec_from_contract(contract)
    df = pd.read_csv(processed_dir(cfg) / "windows_manifest.csv")
    assert len(df) == 36 * 3
    assert ((df.end_frame - df.start_frame) == spec.window_frames).all()
    assert (df.start_frame >= 0).all() and (df.end_frame <= df.total_frames).all()
    assert (df.end_sec - df.start_sec).round(6).eq(spec.window_sec).all()
