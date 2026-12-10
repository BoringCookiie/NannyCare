"""Traitement du signal respiratoire : nettoyage, filtrage, estimation de frequence."""
from __future__ import annotations

import numpy as np
from scipy import signal as sps


def clean_resp_signal(x, max_nan_ratio: float = 0.10, min_std: float = 1e-6):
    """Interpole les trous NaN/Inf courts ; rejette si trop de NaN ou signal constant.

    Retourne (signal_nettoye | None, info).
    """
    x = np.asarray(x, dtype=np.float64).copy()
    bad = ~np.isfinite(x)
    ratio = float(bad.mean()) if x.size else 1.0
    info = {"n_samples": int(x.size), "n_bad": int(bad.sum()), "nan_ratio": ratio, "status": "ok", "reason": None}
    if x.size < 4:
        info.update(status="rejected", reason="signal trop court")
        return None, info
    if ratio > max_nan_ratio:
        info.update(status="rejected", reason=f"nan_ratio {ratio:.3f} > {max_nan_ratio}")
        return None, info
    if bad.any():
        idx = np.arange(x.size)
        x[bad] = np.interp(idx[bad], idx[~bad], x[~bad])
    if float(np.std(x)) < min_std:
        info.update(status="rejected", reason="signal constant")
        return None, info
    return x, info


def bandpass(x, fs: float, band_hz):
    if band_hz is None:
        return np.asarray(x, dtype=np.float64)
    lo, hi = band_hz
    hi = min(hi, 0.45 * fs)
    sos = sps.butter(2, [lo, hi], btype="band", fs=fs, output="sos")
    return sps.sosfiltfilt(sos, np.asarray(x, dtype=np.float64))


def estimate_resp_rate_bpm(x, fs: float, bpm_range=(12.0, 90.0), pad_factor: int = 16) -> float:
    """Frequence respiratoire (resp/min) par FFT (Hann + zero-padding + interpolation parabolique).

    Retourne NaN si le signal est inexploitable (court, constant, non fini).
    """
    x = np.asarray(x, dtype=np.float64)
    if x.size < 8 or not np.isfinite(x).all():
        return float("nan")
    x = sps.detrend(x, type="linear")
    if np.std(x) < 1e-8:
        return float("nan")
    xs = x * np.hanning(x.size)
    nfft = int(2 ** np.ceil(np.log2(x.size * pad_factor)))
    spec = np.abs(np.fft.rfft(xs, nfft)) ** 2
    df_bpm = fs / nfft * 60.0
    freqs = np.arange(spec.size) * df_bpm
    idx = np.where((freqs >= bpm_range[0]) & (freqs <= bpm_range[1]))[0]
    if idx.size == 0:
        return float("nan")
    k = int(idx[np.argmax(spec[idx])])
    delta = 0.0
    if 0 < k < spec.size - 1:
        a, b, c = spec[k - 1], spec[k], spec[k + 1]
        denom = a - 2 * b + c
        if denom != 0:
            delta = float(np.clip(0.5 * (a - c) / denom, -1.0, 1.0))
    return float((k + delta) * df_bpm)


# --- Reference respiratoire fine : pics -> intervalles inter-respiratoires (IBI) ---------
def detect_breath_peaks(signal, fs_hz: float, min_distance_sec: float = 0.6, min_rel_height: float = 0.25):
    """Instants (s, relatifs au debut du signal) des pics respiratoires, raffines au sous-echantillon.

    Valable pour un train d'impulsions lissees (AIR-125/400) comme pour un signal continu.
    Seuil de proeminence relatif a l'etendue du signal."""
    x = np.asarray(signal, dtype=np.float64)
    if x.size < 5 or not np.isfinite(x).all():
        return np.array([])
    rng = float(x.max() - x.min())
    if rng < 1e-8:
        return np.array([])
    xp = np.concatenate([[x.min()], x, [x.min()]])  # pics au bord detectables
    idx, _ = sps.find_peaks(xp, distance=max(1, int(round(min_distance_sec * fs_hz))),
                            prominence=min_rel_height * rng)
    idx = idx - 1
    idx = idx[(idx >= 0) & (idx < x.size)]
    times = []
    for p in idx:
        d = 0.0
        if 0 < p < x.size - 1:
            a, b, c = x[p - 1], x[p], x[p + 1]
            den = a - 2 * b + c
            if den != 0:
                d = float(np.clip(0.5 * (a - c) / den, -0.5, 0.5))
        times.append((p + d) / fs_hz)
    return np.asarray(times)


def _ibi_intervals(peak_times, max_pause_sec, bpm_range):
    pt = np.asarray(peak_times, dtype=np.float64)
    if pt.size < 2:
        return np.array([]), np.array([]), np.array([])
    a, b = pt[:-1], pt[1:]
    gap = b - a
    rate = 60.0 / gap
    ok = (gap <= max_pause_sec) & (rate >= bpm_range[0]) & (rate <= bpm_range[1])
    return a[ok], b[ok], rate[ok]


def _weighted_rate(a, b, rate, t0, t1):
    if a.size == 0 or t1 <= t0:
        return float("nan"), 0.0
    ov = np.clip(np.minimum(t1, b) - np.maximum(t0, a), 0.0, None)
    w = float(ov.sum())
    if w <= 0:
        return float("nan"), 0.0
    return float((ov * rate).sum() / w), w


def window_resp_rate_from_peaks(peak_times, t_start, t_end, context_sec=12.0, max_pause_sec=6.0,
                                bpm_range=(10.0, 90.0)) -> dict:
    """Reference de frequence (resp/min) par IBI, resolution continue.

    rate_bpm : moyenne ponderee par le temps sur la fenetre elargie (contexte centre) ;
    local_rate_bpm : idem strictement sur [t_start, t_end] ; active_fraction : part de la
    fenetre couverte par des intervalles actifs (hors pauses > max_pause_sec)."""
    a, b, r = _ibi_intervals(peak_times, max_pause_sec, bpm_range)
    local, w = _weighted_rate(a, b, r, t_start, t_end)
    dur = t_end - t_start
    if context_sec > dur:
        tc = 0.5 * (t_start + t_end)
        rate, _ = _weighted_rate(a, b, r, tc - context_sec / 2, tc + context_sec / 2)
    else:
        rate = local
    return {"rate_bpm": rate, "local_rate_bpm": local, "active_fraction": float(w / dur) if dur > 0 else 0.0}


def clip_resp_rate_from_peaks(peak_times, max_pause_sec=6.0, bpm_range=(10.0, 90.0)) -> float:
    a, b, r = _ibi_intervals(peak_times, max_pause_sec, bpm_range)
    return float(np.median(r)) if r.size else float("nan")
