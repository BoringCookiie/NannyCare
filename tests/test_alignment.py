import numpy as np
import pytest

from nannycare.data.dummy_generator import generate_dummy_dataset
from nannycare.data.hdf5_io import read_resp_hdf5, write_resp_hdf5
from nannycare.data.video_io import get_video_timestamps, read_video_frames, write_mp4_video
from nannycare.pipeline.step3_annotations import resp_on_grid, target_grid
from nannycare.signal_utils import clean_resp_signal, estimate_resp_rate_bpm

KEYS = {"signal_key": "a/sig", "timestamps_key": "a/t", "sampling_rate_attr": "fs", "default_fs_hz": None}


def test_rate_estimation_42bpm():
    fs = 50.0
    t = np.arange(int(4 * fs)) / fs
    for phase in (0.0, 1.0, 2.5):
        est = estimate_resp_rate_bpm(np.sin(2 * np.pi * 0.7 * t + phase), fs, (12, 90))
        assert abs(est - 42.0) < 1.5


def _pulse_train(times, fs, dur, sigma=2.0, amp=0.1995):
    t = np.arange(int(dur * fs))
    x = np.zeros(t.size)
    for tt in times:
        x += amp * np.exp(-0.5 * ((t - tt * fs) / sigma) ** 2)
    return x


@pytest.mark.parametrize("bpm", [22.5, 36.0])
def test_peaks_ibi_gaussian_pulse_train_10hz(bpm):
    from nannycare.signal_utils import detect_breath_peaks, window_resp_rate_from_peaks
    period = 60.0 / bpm
    times = np.arange(1.0, 59.0, period)
    pk = detect_breath_peaks(_pulse_train(times, 10.0, 60.0), 10.0)
    assert len(pk) == len(times) and np.abs(pk - times).max() < 0.06
    r = window_resp_rate_from_peaks(pk, 20.0, 24.0, 12.0, 6.0, (10, 90))
    assert abs(r["rate_bpm"] - bpm) < 0.5 and abs(r["local_rate_bpm"] - bpm) < 0.5 and r["active_fraction"] > 0.95


def test_peaks_ibi_detects_breathing_pause():
    from nannycare.signal_utils import detect_breath_peaks, window_resp_rate_from_peaks
    times = [5, 7, 9, 17, 19, 21]
    pk = detect_breath_peaks(_pulse_train(times, 10.0, 60.0), 10.0)
    r = window_resp_rate_from_peaks(pk, 11.0, 15.0, 4.0, 6.0, (10, 90))   # pause de 8 s
    assert r["active_fraction"] == 0.0 and np.isnan(r["rate_bpm"])
    r2 = window_resp_rate_from_peaks(pk, 40.0, 44.0, 4.0, 6.0, (10, 90))  # apres le dernier pic
    assert r2["active_fraction"] == 0.0 and np.isnan(r2["rate_bpm"])


def test_peaks_ibi_sinusoid_dummy():
    from nannycare.signal_utils import detect_breath_peaks, window_resp_rate_from_peaks
    t = np.arange(3000) / 50.0
    pk = detect_breath_peaks(np.sin(2 * np.pi * 0.7 * t + 1.0), 50.0)
    r = window_resp_rate_from_peaks(pk, 20.0, 24.0, 12.0, 6.0, (10, 90))
    assert abs(r["rate_bpm"] - 42.0) < 0.5


def test_rate_nan_on_flat_signal():
    assert np.isnan(estimate_resp_rate_bpm(np.zeros(200), 50.0))


def test_clean_signal_interpolates_and_rejects():
    x = np.sin(np.linspace(0, 20, 300))
    x[[5, 50, 120]] = np.nan
    c, info = clean_resp_signal(x, 0.1)
    assert c is not None and np.isfinite(c).all() and info["n_bad"] == 3
    x[:100] = np.nan
    assert clean_resp_signal(x, 0.1)[0] is None
    assert clean_resp_signal(np.ones(100), 0.1)[0] is None


def test_hdf5_roundtrip_and_tbd_keys(tmp_path):
    sig = np.arange(100, dtype=float)
    write_resp_hdf5(tmp_path / "x.h5", sig, np.arange(100) / 25.0, 25.0, KEYS)
    r = read_resp_hdf5(tmp_path / "x.h5", KEYS)
    assert r["fs_hz"] == 25.0 and np.allclose(r["signal"], sig)
    # timestamps reconstruits si cle absente
    r2 = read_resp_hdf5(tmp_path / "x.h5", {**KEYS, "timestamps_key": None})
    assert np.allclose(r2["timestamps"], np.arange(100) / 25.0)
    with pytest.raises(ValueError):
        read_resp_hdf5(tmp_path / "x.h5", {**KEYS, "signal_key": "TBD_AIR400"})


def test_video_8hz_resampled_to_4hz_matches_50hz_signal(tmp_path):
    frames = np.random.randint(0, 255, (48, 32, 32, 3), dtype=np.uint8)
    write_mp4_video(tmp_path / "v.mp4", frames, 8.0)
    ts, fps, _ = get_video_timestamps(tmp_path / "v.mp4")
    assert len(ts) == 48 and abs(fps - 8.0) < 1e-6 and np.allclose(np.diff(ts), 1 / 8.0, atol=1e-3)
    grid = target_grid(48 / 8.0, 300 / 50.0, 4.0)
    assert len(grid) == 24
    out, _, ts_src = read_video_frames(tmp_path / "v.mp4", target_times=grid)
    sig = np.sin(2 * np.pi * 0.7 * np.arange(300) / 50.0)
    resp = resp_on_grid(sig, 50.0, 0.0, grid)
    assert out.shape[0] == len(resp) == len(grid)
    assert np.abs(ts_src - grid).max() <= 1 / 16.0 + 1e-3
    assert np.allclose(resp, np.sin(2 * np.pi * 0.7 * grid), atol=1e-2)


def test_resp_offset_shifts_signal():
    grid = np.arange(8) / 4.0
    sig = np.arange(300, dtype=float)
    a = resp_on_grid(sig, 50.0, 0.0, grid, resp_offset_sec=0.0)
    b = resp_on_grid(sig, 50.0, 0.0, grid, resp_offset_sec=0.5)
    assert np.all(b <= a)


def test_pipeline_alignment_controls(pipeline_env):
    _, _, reports = pipeline_env
    assert reports["controls"]["checks"]["video_target_alignment"]["passed"]
    assert reports["annotations"]["n_recordings"] == 36
    assert max(r["max_time_misalignment_sec"] for r in reports["annotations"]["records"]) <= 1 / 16.0 + 1e-3
