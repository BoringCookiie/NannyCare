import numpy as np
import pytest

from nannycare.models.spectral_flow import compute_adaptive_band_hz, estimate_spectral_from_1d


@pytest.mark.parametrize("bpm", [16.0, 22.0, 35.0])
def test_spectral_estimator_recovers_sinusoid_with_noise(bpm):
    rng = np.random.default_rng(42)
    fs = 4.0
    t = np.arange(int(30.0 * fs)) / fs  # 30 s a 4 Hz
    sig = np.sin(2.0 * np.pi * (bpm / 60.0) * t + 0.4) + rng.normal(0.0, 0.25, size=t.size)
    # Bande adaptative typique (p1=14, p99=42 avec marge 20 % -> ~[0.187, 0.84] Hz)
    band = compute_adaptive_band_hz([14.0, 22.0, 42.0], fs=fs, margin=0.20)
    res = estimate_spectral_from_1d(sig, fs=fs, band_hz=band, subharm_ratio=None)
    assert abs(res["bpm"] - bpm) <= 1.0, f"attendu {bpm}, obtenu {res['bpm']}"


def test_spectral_estimator_subharmonic_recovers_fundamental_with_dominant_2f():
    rng = np.random.default_rng(7)
    fs = 4.0
    t = np.arange(int(30.0 * fs)) / fs
    f0 = 16.0 / 60.0  # 16 resp/min
    # Harmonique 2f (32 resp/min) dominante en amplitude (1.5x la fondamentale) + bruit
    sig = 0.8 * np.sin(2.0 * np.pi * f0 * t) + 1.4 * np.sin(2.0 * np.pi * 2.0 * f0 * t + 0.7)
    sig = sig + rng.normal(0.0, 0.15, size=t.size)
    band = (0.18, 0.85)
    raw = estimate_spectral_from_1d(sig, fs=fs, band_hz=band, subharm_ratio=None)
    assert abs(raw["bpm"] - 32.0) <= 1.0  # sans test sous-harmonique, le pic 2f domine
    corr = estimate_spectral_from_1d(sig, fs=fs, band_hz=band, subharm_ratio=0.25)
    assert corr["corrected_to_half"] is True
    assert abs(corr["bpm"] - 16.0) <= 1.0
