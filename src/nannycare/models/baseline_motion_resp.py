"""Baseline simple et non apprise : estimation de la frequence respiratoire depuis la video.

Signal 1D extrait par difference temporelle de niveaux de gris dans la zone centrale (ROI thoracique
approximative : 50 % central en hauteur et largeur), filtre passe-bande [0.15, 1.5] Hz, puis
estimation de frequence par FFT (Hann + zero-padding) ou comptage de pics sur la fenetre (4 s)
et sur un contexte centre de 12 s (pour comparer a resolution equivalente).
"""
from __future__ import annotations

import numpy as np

from ..signal_utils import bandpass, detect_breath_peaks, estimate_resp_rate_bpm, window_resp_rate_from_peaks


def extract_thoracic_motion_signal(frames: np.ndarray, roi_frac: float = 0.5) -> np.ndarray:
    """frames : (N, H, W[, C]) uint8/float. Retourne un signal 1D (N,) de mouvement central.

    Utilise la moyenne des differences signees (et variation d'intensite) dans la zone centrale
    pour capter l'oscillation periodique d'inspiration/expiration sans apprentissage.
    """
    x = frames[..., 0].astype(np.float64) if frames.ndim == 4 else frames.astype(np.float64)
    _, h, w = x.shape
    r0, r1 = int(h * (0.5 - roi_frac / 2)), int(h * (0.5 + roi_frac / 2))
    c0, c1 = int(w * (0.5 - roi_frac / 2)), int(w * (0.5 + roi_frac / 2))
    roi = x[:, r0:r1, c0:c1]
    # Moyenne spatiale par frame (variation d'intensite due au soulevement thoracique)
    mean_sig = roi.mean(axis=(1, 2))
    # Derivee temporelle (difference inter-frames) pour supprimer la derive lente
    diff_sig = np.zeros_like(mean_sig)
    diff_sig[1:] = np.diff(mean_sig)
    return diff_sig


def predict_recording_windows_baseline(frames: np.ndarray, fps: float, starts: np.ndarray, ends: np.ndarray,
                                       bpm_range=(10.0, 90.0), method: str = "fft_12s") -> np.ndarray:
    """Estime la frequence respiratoire (resp/min) pour chaque fenetre [s, e) d'un enregistrement.

    Methodes :
    - 'fft_4s'  : FFT (Hann + zero-padding) strictement sur les 16 frames de la fenetre de 4 s.
    - 'fft_12s' : FFT sur un contexte video centre de 12 s (meme contexte que la reference peaks_ibi).
    - 'peaks'   : comptage de pics / IBI sur le signal de mouvement filtre de l'enregistrement.
    """
    sig = extract_thoracic_motion_signal(frames)
    if sig.size >= 15:
        sig = bandpass(sig, fps, (bpm_range[0] / 60.0, min(bpm_range[1] / 60.0, 0.45 * fps)))
    n = sig.size
    preds = np.full(len(starts), np.nan, dtype=np.float64)
    if method == "peaks":
        pt = detect_breath_peaks(sig, fps, min_distance_sec=0.6, min_rel_height=0.20)
        for i, (s, e) in enumerate(zip(starts, ends)):
            preds[i] = window_resp_rate_from_peaks(pt, s / fps, e / fps, context_sec=12.0,
                                                   max_pause_sec=6.0, bpm_range=bpm_range)["rate_bpm"]
        return preds
    half_ctx = int(round(6.0 * fps))  # 12 s total
    for i, (s, e) in enumerate(zip(starts, ends)):
        if method == "fft_12s":
            mid = (int(s) + int(e)) // 2
            a, b = max(0, mid - half_ctx), min(n, mid + half_ctx)
            seg = sig[a:b]
        else:
            seg = sig[int(s):int(e)]
        preds[i] = estimate_resp_rate_bpm(seg, fps, bpm_range=bpm_range)
    return preds
