"""Module Pole 3 v1 (Frequence respiratoire) avec sortie standardisee :
    {rate_bpm, confidence, valid, fallback_used}

Conserve les deux backends demandes a l'Etape 3 :
- `spectral_old_band` : estimateur spectral fige `old_band_fb_smooth3` (flux optique Farneback
  112x112 plein cadre, ROI centrale 50 %, PCA PC1, bande [0,25 ; 0,75] Hz, confiance +/-0,05 Hz,
  garde mouvement hors bande, repli causal, lissage median 3 fenetres). Les seuils sont lus depuis
  `configs/respiration_v1.yaml` (calibrage sur toutes les donnees disponibles ; l'estimation
  independante reste celle du LOGO imbrique : Delta-MAE -0,445 / -0,935).
- `deepphys` : poids des auteurs d'AIR-400 (`DeepPhys_Deep_Body_best.pth`, poids des auteurs,
  non evalue de facon independante), pouvant recevoir une boite corps derivee de la pose
  (`external_roi_box`, option non validee en LOGO) au lieu de `yolov8m.pt` (AGPL-3.0).

Regles de securite :
- Signal secondaire, 30 s d'historique requis, ne declenche pas d'alerte seul.
- `valid = False` signifie explicitement « ne pas utiliser rate_bpm ».
"""
from __future__ import annotations

import hashlib
from collections import deque
from pathlib import Path
from typing import Any, Optional, Sequence

import cv2
import numpy as np
import yaml

from nannycare.config import PROJECT_ROOT
from nannycare.models.air400_deepphys import (
    DEFAULT_BODY_DETECTOR,
    DEFAULT_CHECKPOINT,
    DEFAULT_FACE_DETECTOR,
    Air400DeepPhysAdapter,
)
from nannycare.models.spectral_flow import (
    estimate_spectral_from_1d,
    extract_flow_pca_and_oob,
)

DEFAULT_RESPIRATION_CONFIG = PROJECT_ROOT / "configs" / "respiration_v1.yaml"


def load_respiration_v1_config(config_path: str | Path = DEFAULT_RESPIRATION_CONFIG) -> tuple[dict[str, Any], str]:
    """Charge `configs/respiration_v1.yaml` et retourne `(config_dict, sha256_hex)`."""
    p = Path(config_path)
    if not p.is_file():
        raise FileNotFoundError(f"Configuration respiration introuvable : {p}")
    raw = p.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    cfg = yaml.safe_load(raw.decode("utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError(f"Configuration respiration invalide : {p}")
    return cfg, sha


def derive_body_bbox_from_pose(
    keypoints_xy: np.ndarray,
    scores: np.ndarray,
    img_w: int,
    img_h: int,
    min_score: float = 0.01,
    margin: float = 0.15,
) -> Optional[list[float]]:
    """Derive une boite corps [x, y, w, h] depuis les 17 keypoints FiDIP (alternative a yolov8m.pt)."""
    kxy = np.asarray(keypoints_xy, dtype=np.float32)
    ksc = np.asarray(scores, dtype=np.float32).reshape(-1)
    valid_pts = [kxy[i] for i in range(min(len(kxy), len(ksc))) if ksc[i] > min_score and np.isfinite(kxy[i]).all()]
    if len(valid_pts) < 4:
        return None
    pts = np.asarray(valid_pts, dtype=np.float32)
    x0, y0 = float(np.min(pts[:, 0])), float(np.min(pts[:, 1]))
    x1, y1 = float(np.max(pts[:, 0])), float(np.max(pts[:, 1]))
    bw, bh = max(x1 - x0, 16.0), max(y1 - y0, 16.0)
    mx, my = margin * bw, margin * bh
    rx0 = max(0.0, x0 - mx)
    ry0 = max(0.0, y0 - my)
    rx1 = min(float(img_w), x1 + mx)
    ry1 = min(float(img_h), y1 + my)
    if rx1 - rx0 < 16.0 or ry1 - ry0 < 16.0:
        return None
    return [rx0, ry0, rx1 - rx0, ry1 - ry0]


class SpectralRespirationEstimator:
    """Estimateur spectral fige `old_band_fb_smooth3` (fenetre 30 s, 4 Hz, bande [0,25 ; 0,75] Hz).

    Tous les seuils (confiance, garde mouvement hors bande, mediane de repli) sont lus depuis
    `configs/respiration_v1.yaml` (aucun seuil code en dur).
    Par defaut (`roi_box_xywh=None`), la ROI centrale 50 % est extraite apres calcul du flux
    Farneback 112x112 plein cadre — normalisation 1:1 identique a l'evaluation LOGO imbriquee.
    La variante `roi_box_xywh` (ROI corps derivee de la pose) est une option explicite NON VALIDEE en LOGO.
    """

    def __init__(
        self,
        config_path: str | Path = DEFAULT_RESPIRATION_CONFIG,
        band_hz: Optional[tuple[float, float]] = None,
        conf_threshold: Optional[float] = None,
        oob_energy_max: Optional[float] = None,
        fallback_median_bpm: Optional[float] = None,
        smooth_window: Optional[int] = None,
        flow_size: Optional[tuple[int, int]] = None,
        roi_frac: Optional[float] = None,
    ) -> None:
        cfg, cfg_sha = load_respiration_v1_config(config_path)
        self.config_path = Path(config_path)
        self.config_sha256 = cfg_sha
        b_cfg = cfg["band_hz"]
        self.band_hz = (float(b_cfg[0]), float(b_cfg[1])) if band_hz is None else (float(band_hz[0]), float(band_hz[1]))
        self.conf_threshold = float(cfg["conf_threshold"]) if conf_threshold is None else float(conf_threshold)
        self.oob_energy_max = float(cfg["oob_energy_max"]) if oob_energy_max is None else float(oob_energy_max)
        self.fallback_median_bpm = (
            float(cfg["fallback_median_bpm"]) if fallback_median_bpm is None else float(fallback_median_bpm)
        )
        self.smooth_window = max(1, int(cfg["smooth_window"]) if smooth_window is None else int(smooth_window))
        fsz = cfg["flow_size"] if flow_size is None else flow_size
        self.flow_size = (int(fsz[0]), int(fsz[1]))
        self.roi_frac = float(cfg.get("roi_frac", 0.5)) if roi_frac is None else float(roi_frac)
        self._last_reliable_bpm: Optional[float] = None
        self._history: deque[float] = deque(maxlen=self.smooth_window)

    def reset_state(self) -> None:
        self._last_reliable_bpm = None
        self._history.clear()

    @staticmethod
    def _to_gray_u8(frame: np.ndarray) -> np.ndarray:
        if frame.ndim == 2:
            return frame.astype(np.uint8)
        if frame.shape[2] == 1:
            return frame[:, :, 0].astype(np.uint8)
        return cv2.cvtColor(frame.astype(np.uint8), cv2.COLOR_RGB2GRAY)

    def _compute_farneback_flow(
        self,
        frames_rgb: np.ndarray,
        roi_box_xywh: Optional[Sequence[float]] = None,
    ) -> np.ndarray:
        n, h, w = frames_rgb.shape[:3]
        if roi_box_xywh is not None:
            # Option explicite ROI corps derivee de la pose — NON VALIDEE en LOGO
            bx, by, bw, bh = [float(v) for v in roi_box_xywh[:4]]
            x0, y0 = max(0, int(round(bx))), max(0, int(round(by)))
            x1, y1 = min(w, int(round(bx + bw))), min(h, int(round(by + bh)))
            if x1 - x0 < 16 or y1 - y0 < 16:
                x0, y0, x1, y1 = 0, 0, w, h
        else:
            # Mode par defaut (evalue en LOGO) : flux Farneback 112x112 PLEIN CADRE,
            # puis extraction de la ROI centrale 50 % dans `extract_flow_pca_and_oob(..., roi_frac=0.5)`.
            x0, y0, x1, y1 = 0, 0, w, h

        grays = []
        for i in range(n):
            crop = frames_rgb[i, y0:y1, x0:x1]
            g = self._to_gray_u8(crop)
            g = cv2.resize(g, self.flow_size, interpolation=cv2.INTER_AREA)
            grays.append(g)

        # Meme convention de longueur N (flows[0] = 0, flows[t] = Farneback(t-1 -> t)) que run_resp_rate_day1.py
        flows = np.zeros((n, self.flow_size[1], self.flow_size[0], 2), dtype=np.float32)
        for i in range(1, n):
            flows[i] = cv2.calcOpticalFlowFarneback(
                grays[i - 1], grays[i], None, 0.5, 3, 15, 3, 5, 1.2, 0
            )
        return flows

    def estimate_window(
        self,
        frames_rgb: Optional[np.ndarray],
        fps: float,
        roi_box_xywh: Optional[Sequence[float]] = None,
    ) -> dict[str, Any]:
        """Estime {rate_bpm, confidence, valid, fallback_used} sur une fenetre video (T, H, W, C).

        Par defaut (`roi_box_xywh=None`), utilise la ROI centrale 50 % (configuration evaluee en LOGO).
        """
        if frames_rgb is None or not isinstance(frames_rgb, np.ndarray) or frames_rgb.ndim != 4 or frames_rgb.shape[0] < 16:
            return {"rate_bpm": None, "confidence": 0.0, "valid": False, "fallback_used": True}
        if not np.isfinite(frames_rgb).all() or fps <= 0:
            return {"rate_bpm": None, "confidence": 0.0, "valid": False, "fallback_used": True}

        # Rejeter une entree quasi-constante ou tres floue
        gray0 = self._to_gray_u8(frames_rgb[0])
        if float(np.std(gray0)) < 2.0 or float(cv2.Laplacian(gray0, cv2.CV_64F).var()) < 8.0:
            return {"rate_bpm": None, "confidence": 0.0, "valid": False, "fallback_used": True}

        # Sous-echantillonner vers ~4 Hz si fps > 5
        step = max(1, int(round(fps / 4.0))) if fps > 5.0 else 1
        eff_fps = float(fps) / float(step)
        sub_frames = frames_rgb[::step]
        if sub_frames.shape[0] < 12:
            return {"rate_bpm": None, "confidence": 0.0, "valid": False, "fallback_used": True}

        flows = self._compute_farneback_flow(sub_frames, roi_box_xywh=roi_box_xywh)
        sig_1d, oob_energy = extract_flow_pca_and_oob(
            flows,
            fs=eff_fps,
            band_hz=self.band_hz,
            roi_frac=1.0 if roi_box_xywh is not None else self.roi_frac,
        )
        self._last_oob_energy = float(oob_energy)
        spec_out = estimate_spectral_from_1d(sig_1d, fs=eff_fps, band_hz=self.band_hz, subharm_ratio=None)
        bpm_raw = float(spec_out["bpm"])
        conf = float(spec_out["conf"])

        reliable = bool(
            np.isfinite(bpm_raw)
            and conf >= self.conf_threshold
            and oob_energy <= self.oob_energy_max
        )
        if reliable:
            self._last_reliable_bpm = float(bpm_raw)
            self._history.append(float(bpm_raw))
            rate_out = float(np.median(list(self._history)))
            return {
                "rate_bpm": rate_out,
                "confidence": float(np.clip(conf, 0.0, 1.0)),
                "valid": True,
                "fallback_used": False,
            }

        # Repli : derniere estimation fiable si existante, sinon mediane de repli, mais valid=False
        fb_val = self._last_reliable_bpm if self._last_reliable_bpm is not None else self.fallback_median_bpm
        self._history.append(float(fb_val))
        return {
            "rate_bpm": float(np.median(list(self._history))),
            "confidence": float(np.clip(conf, 0.0, 1.0)),
            "valid": False,
            "fallback_used": True,
        }


class DeepPhysRespirationEstimator:
    """Wrapper standardise `{rate_bpm, confidence, valid, fallback_used}` autour de DeepPhys_Deep_Body_best.pth."""

    def __init__(
        self,
        checkpoint_path: str | Path = DEFAULT_CHECKPOINT,
        body_detector_path: Optional[str | Path] = DEFAULT_BODY_DETECTOR,
        face_detector_path: Optional[str | Path] = DEFAULT_FACE_DETECTOR,
        of_method: str = "deep",
        conf_threshold: float = 0.50,
        load_detectors: bool = True,
        device: Optional[str] = None,
    ) -> None:
        self.conf_threshold = float(conf_threshold)
        self.adapter = Air400DeepPhysAdapter(
            checkpoint_path=checkpoint_path,
            body_detector_path=body_detector_path,
            face_detector_path=face_detector_path,
            of_method=of_method,
            load_detectors=load_detectors,
            device=device,
        )

    def estimate_window(
        self,
        frames_rgb: Optional[np.ndarray],
        fps: float,
        roi_box_xywh: Optional[Sequence[float]] = None,
    ) -> dict[str, Any]:
        if frames_rgb is None or not isinstance(frames_rgb, np.ndarray) or frames_rgb.ndim != 4 or frames_rgb.shape[0] < 16:
            return {"rate_bpm": None, "confidence": 0.0, "valid": False, "fallback_used": True}
        if not np.isfinite(frames_rgb).all() or fps <= 0:
            return {"rate_bpm": None, "confidence": 0.0, "valid": False, "fallback_used": True}
        gray0 = cv2.cvtColor(frames_rgb[0].astype(np.uint8), cv2.COLOR_RGB2GRAY)
        if float(np.std(gray0)) < 2.0 or float(cv2.Laplacian(gray0, cv2.CV_64F).var()) < 8.0:
            return {"rate_bpm": None, "confidence": 0.0, "valid": False, "fallback_used": True}

        dur = float(frames_rgb.shape[0]) / float(fps)
        res = self.adapter.predict_frames(
            frames_rgb=frames_rgb,
            fps=fps,
            window_sec=max(4.0, dur),
            stride_sec=max(4.0, dur),
            external_roi_box=roi_box_xywh,
        )
        rate = float(res["resp_rate_bpm"])
        conf = float(np.clip(res["resp_confidence"], 0.0, 1.0))
        valid = bool(np.isfinite(rate) and (10.0 <= rate <= 90.0) and conf >= self.conf_threshold)
        return {
            "rate_bpm": rate if np.isfinite(rate) else None,
            "confidence": conf,
            "valid": valid,
            "fallback_used": not valid,
        }
