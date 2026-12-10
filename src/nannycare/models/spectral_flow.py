"""Estimateur spectral non appris sur flux optique 1D (bande adaptative + test sous-harmonique f/2)."""
from __future__ import annotations

import numpy as np

from ..signal_utils import bandpass


def compute_adaptive_band_hz(train_ref_bpm, fs: float = 4.0, margin: float = 0.20) -> tuple[float, float]:
    """Bande [f_lo, f_hi] Hz calculee UNIQUEMENT depuis les references du train (p1 et p99 +/- margin)."""
    a = np.asarray(train_ref_bpm, dtype=np.float64)
    a = a[np.isfinite(a)]
    p01, p99 = float(np.percentile(a, 1)), float(np.percentile(a, 99))
    f_lo = max(0.05, (p01 / 60.0) * (1.0 - margin))
    f_hi = min(0.45 * fs, (p99 / 60.0) * (1.0 + margin))
    return float(f_lo), float(f_hi)


def extract_flow_pca_and_oob(flow_win: np.ndarray, fs: float = 4.0, band_hz=(0.25, 0.75), roi_frac: float = 0.5):
    """Retourne (sig_1d_pca, motion_oob_energy) depuis une fenetre de flux optique (T, H, W, 2)."""
    _, h, w, _ = flow_win.shape
    r0, r1 = int(h * (0.5 - roi_frac / 2)), int(h * (0.5 + roi_frac / 2))
    c0, c1 = int(w * (0.5 - roi_frac / 2)), int(w * (0.5 + roi_frac / 2))
    v = flow_win[:, r0:r1, c0:c1, :].astype(np.float64).mean(axis=(1, 2))
    vc = v - v.mean(axis=0, keepdims=True)
    n = len(vc)
    if n < 16 or np.linalg.norm(vc) < 1e-12:
        return np.zeros(n, dtype=np.float64), 0.0
    win = np.hanning(n)
    nfft = 4096
    freqs = np.fft.rfftfreq(nfft, d=1.0 / fs)
    px = np.abs(np.fft.rfft(vc[:, 0] * win, nfft)) ** 2
    py = np.abs(np.fft.rfft(vc[:, 1] * win, nfft)) ** 2
    p_tot = (px + py) / (np.sum(win ** 2) * n)
    oob_mask = (freqs > 0.0) & ((freqs < band_hz[0]) | (freqs > band_hz[1]))
    motion_oob = float(p_tot[oob_mask].sum())
    _, _, vt = np.linalg.svd(vc, full_matrices=False)
    return vc @ vt[0], motion_oob


def _refine_peak_freq(spec: np.ndarray, k: int, df: float) -> float:
    delta = 0.0
    if 0 < k < spec.size - 1:
        a, b, c = spec[k - 1], spec[k], spec[k + 1]
        den = a - 2 * b + c
        if den != 0:
            delta = float(np.clip(0.5 * (a - c) / den, -1.0, 1.0))
    return float((k + delta) * df)


def estimate_spectral_from_1d(sig_1d: np.ndarray, fs: float = 4.0, band_hz=(0.15, 0.85),
                              subharm_ratio: float | None = None,
                              conf_half_bw_hz: float = 0.05) -> dict:
    """Estime la frequence respiratoire (resp/min) + confiance depuis un signal 1D.

    Si subharm_ratio est fourni et f_peak / 2 >= band_hz[0], compare l'energie dans +/-0.05 Hz
    autour de f_peak/2 a celle autour de f_peak ; si le ratio >= subharm_ratio, retient le pic a f/2.
    """
    sig = np.asarray(sig_1d, dtype=np.float64)
    n = sig.size
    if n < 16 or not np.isfinite(sig).all() or np.std(sig) < 1e-12:
        return {"bpm": float("nan"), "bpm_no_subharm": float("nan"), "conf": 0.0,
                "corrected_to_half": False, "subharm_energy_ratio": 0.0}

    sig_bp = bandpass(sig, fs, band_hz)
    win = np.hanning(n)
    xs = (sig_bp - sig_bp.mean()) * win
    nfft = 4096
    df = fs / nfft
    freqs = np.fft.rfftfreq(nfft, d=1.0 / fs)
    spec = np.abs(np.fft.rfft(xs, nfft)) ** 2

    in_mask = (freqs >= band_hz[0]) & (freqs <= band_hz[1])
    e_band = float(spec[in_mask].sum())
    if e_band <= 1e-18:
        return {"bpm": float("nan"), "bpm_no_subharm": float("nan"), "conf": 0.0,
                "corrected_to_half": False, "subharm_energy_ratio": 0.0}

    idx = np.where(in_mask)[0]
    k_peak = int(idx[np.argmax(spec[idx])])
    f_peak = _refine_peak_freq(spec, k_peak, df)
    e_peak = float(spec[in_mask & (np.abs(freqs - f_peak) <= conf_half_bw_hz)].sum())

    # Test de sous-harmonique f -> f/2
    f_final = f_peak
    corrected = False
    ratio_half = 0.0
    f_half_target = 0.5 * f_peak
    if f_half_target >= band_hz[0]:
        half_mask = in_mask & (np.abs(freqs - f_half_target) <= conf_half_bw_hz)
        if half_mask.any():
            e_half = float(spec[half_mask].sum())
            ratio_half = e_half / max(e_peak, 1e-18)
            if subharm_ratio is not None and ratio_half >= subharm_ratio:
                h_idx = np.where(half_mask)[0]
                k_half = int(h_idx[np.argmax(spec[h_idx])])
                f_final = _refine_peak_freq(spec, k_half, df)
                corrected = True

    e_final = float(spec[in_mask & (np.abs(freqs - f_final) <= conf_half_bw_hz)].sum())
    conf = float(e_final / e_band)
    return {
        "bpm": 60.0 * f_final,
        "bpm_no_subharm": 60.0 * f_peak,
        "conf": conf,
        "corrected_to_half": corrected,
        "subharm_energy_ratio": float(ratio_half),
    }
