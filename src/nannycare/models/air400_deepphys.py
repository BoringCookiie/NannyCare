"""Adaptateur Pole 3 NANNYCARE autour du modele officiel AIR-400 (DeepPhys + DeepFlow + YOLOv8).

Encapsule `third_party/air-400` (Song et al., WACV 2026, licence MIT) pour :
- estimer la courbe respiratoire et la frequence respiratoire (resp/min),
- produire un indice de confiance spectral [0, 1] utilisable par le module de fusion,
- accepter soit une detection ROI interne (YOLOv8m corps), soit un ROI externe fourni par le Pole Pose,
- emettre des payloads JSON conformes a `configs/interface_contract_v0.yaml`.

Note de securite / honnetete :
- Ce module estime la respiration et fournit un score de confiance. Il n'est PAS valide cliniquement
  pour declencher seul une alerte medicale (`alert_trigger=False` par defaut).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Optional, Sequence

import cv2
import numpy as np
import scipy.signal as sp_signal
import torch

from nannycare.config import PROJECT_ROOT, load_contract
from nannycare.contract import validate_pole3_payload

AIR400_REPO_DIR = PROJECT_ROOT / "third_party" / "air-400"
DEFAULT_CHECKPOINT = AIR400_REPO_DIR / "checkpoints" / "DeepPhys_Deep_Body_best.pth"
DEFAULT_BODY_DETECTOR = AIR400_REPO_DIR / "roi_detectors" / "yolov8m.pt"
DEFAULT_FACE_DETECTOR = AIR400_REPO_DIR / "roi_detectors" / "yolov8n-face.pt"
DEFAULT_CONTRACT_PATH = PROJECT_ROOT / "configs" / "interface_contract_v0.yaml"


def _ensure_air400_on_path() -> None:
    repo_str = str(AIR400_REPO_DIR)
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)


def _compute_spectral_rr_and_confidence(
    waveform: np.ndarray,
    fs: float,
    band_hz: tuple[float, float] = (0.30, 1.00),
    conf_half_width_hz: float = 0.05,
) -> tuple[float, float]:
    """Calcule la frequence dominante (resp/min) et la concentration spectrale [0, 1]."""
    sig = np.asarray(waveform, dtype=np.float64).reshape(-1)
    if sig.size < 8 or not np.isfinite(sig).all() or float(np.std(sig)) < 1e-8:
        return float("nan"), 0.0
    nfft = max(1024, 1 << (sig.size - 1).bit_length())
    freqs, pxx = sp_signal.periodogram(sig, fs=fs, nfft=nfft, detrend=False)
    mask = (freqs >= band_hz[0]) & (freqs <= band_hz[1])
    if not np.any(mask):
        return float("nan"), 0.0
    f_band = freqs[mask]
    p_band = pxx[mask]
    total_power = float(np.sum(p_band))
    if total_power <= 1e-12:
        return float("nan"), 0.0
    peak_idx = int(np.argmax(p_band))
    peak_f = float(f_band[peak_idx])
    peak_window = np.abs(f_band - peak_f) <= conf_half_width_hz
    confidence = float(np.clip(np.sum(p_band[peak_window]) / total_power, 0.0, 1.0))
    return peak_f * 60.0, confidence


def _compute_motion_metrics(flow: np.ndarray, fps: float, roi_w: float) -> dict[str, float]:
    """Derive des indicateurs de dynamique de mouvement normalises a partir du flux optique ROI."""
    if flow.size == 0 or roi_w <= 0:
        return {"amplitude": 0.0, "velocity": 0.0, "trajectory_disp": 0.0}
    dx = flow[..., 0].astype(np.float64)
    dy = flow[..., 1].astype(np.float64)
    mag = flow[..., 2].astype(np.float64)
    mean_mag_norm = float(np.mean(mag) / max(roi_w, 1.0))
    mean_dx = np.mean(dx, axis=(1, 2))
    mean_dy = np.mean(dy, axis=(1, 2))
    traj_x = np.cumsum(mean_dx)
    traj_y = np.cumsum(mean_dy)
    disp = float(np.hypot(traj_x[-1], traj_y[-1]) / max(roi_w, 1.0)) if traj_x.size else 0.0
    return {
        "amplitude": float(np.percentile(mag, 90) / max(roi_w, 1.0)),
        "velocity": float(mean_mag_norm * fps),
        "trajectory_disp": disp,
    }


def _read_video_rgb(video_path: str | Path) -> tuple[np.ndarray, float]:
    """Lit une video MP4/AVI en tableau RGB uint8 (T, H, W, 3) et retourne (frames, fps)."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Impossible d'ouvrir la video : {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if not np.isfinite(fps) or fps <= 0:
        fps = 10.0
    frames: list[np.ndarray] = []
    while True:
        ok, frame_bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise RuntimeError(f"Aucune frame decodee depuis : {video_path}")
    return np.asarray(frames, dtype=np.uint8), fps


class Air400DeepPhysAdapter:
    """Adaptateur d'inference DeepPhys (AIR-400) vers le contrat Pole 3 NANNYCARE."""

    def __init__(
        self,
        checkpoint_path: str | Path | None = DEFAULT_CHECKPOINT,
        body_detector_path: str | Path | None = DEFAULT_BODY_DETECTOR,
        face_detector_path: str | Path | None = DEFAULT_FACE_DETECTOR,
        contract_path: str | Path = DEFAULT_CONTRACT_PATH,
        of_method: str = "deep",
        infant_region: str = "Body",
        band_hz: tuple[float, float] = (0.30, 1.00),
        device: Optional[str] = None,
        batch_size: int = 64,
        load_detectors: bool = True,
    ) -> None:
        _ensure_air400_on_path()
        from models.deep_phys import DeepPhys
        from processors.post_processor import PostProcessor
        from processors.pre_processor import PreProcessor

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.of_method = of_method
        self.infant_region = infant_region
        self.band_hz = band_hz
        self.batch_size = int(batch_size)
        self.contract = load_contract(contract_path)
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path is not None else None

        self.preprocess_config: dict[str, Any] = {
            "DO_DOWNSAMPLE_BEFORE_PREPROCESS": True,
            "DOWNSAMPLE_SIZE_BEFORE_PREPROCESS": [320, 180],
            "DATA_NORMALIZE_TYPE": "Standardized",
            "LABEL_NORMALIZE_TYPE": "DiffNormalized",
            "FLOW_NORMALIZE_TYPE": "Standardized",
            "DO_CHUNK": False,
            "CHUNK_LENGTH": 0,
            "DO_CROP_INFANT_REGION": bool(load_detectors and body_detector_path is not None),
            "DYNAMIC_DETECTION": True,
            "DYNAMIC_DETECTION_FREQUENCY": 10,
            "INFANT_REGION": infant_region,
            "BODY_CONF_THRESHOLD": 0.25,
            "FACE_CONF_THRESHOLD": 0.5,
            "CHEST_SHIFT_ALPHA": 0.2,
            "DO_OPTICAL_FLOW": True,
            "OF_METHOD": of_method,
            "DO_DOWNSAMPLE_BEFORE_TRAINING": True,
            "DOWNSAMPLE_SIZE_BEFORE_TRAINING": [96, 96],
        }

        self.pre_processor = PreProcessor(
            self.preprocess_config,
            str(body_detector_path) if body_detector_path is not None else "",
            str(face_detector_path) if face_detector_path is not None else "",
        )
        self.post_processor = PostProcessor()

        self.model = DeepPhys(in_channels=3, img_size=96)
        if self.checkpoint_path is not None:
            if not self.checkpoint_path.is_file():
                raise FileNotFoundError(f"Checkpoint introuvable : {self.checkpoint_path}")
            state = torch.load(str(self.checkpoint_path), map_location="cpu", weights_only=True)
            if isinstance(state, dict) and any(k.startswith("module.") for k in state.keys()):
                state = {k.replace("module.", "", 1): v for k, v in state.items()}
            self.model.load_state_dict(state)
        self.model = self.model.to(self.device).eval()

    def predict_frames(
        self,
        frames_rgb: np.ndarray,
        fps: float,
        recording_id: str = "unknown_recording",
        subject_id: str = "unknown_subject",
        window_sec: float = 30.0,
        stride_sec: float = 5.0,
        external_roi_box: Optional[Sequence[float]] = None,
    ) -> dict[str, Any]:
        """Execute l'inference complete sur un buffer RGB (T, H, W, 3) et retourne resultat + payloads Pole 3."""
        t0 = time.perf_counter()
        frames = np.asarray(frames_rgb, dtype=np.float32)
        if frames.ndim != 4 or frames.shape[-1] != 3:
            raise ValueError(f"Attendu frames_rgb (T, H, W, 3), recu {frames.shape}")
        if frames.shape[0] < 10:
            raise ValueError(f"Buffer trop court ({frames.shape[0]} frames) pour estimer la respiration.")

        orig_h, orig_w = frames.shape[1], frames.shape[2]
        target_w, target_h = self.preprocess_config["DOWNSAMPLE_SIZE_BEFORE_PREPROCESS"]
        frames_ds, _ = self.pre_processor._resize_frames(frames, [target_w, target_h])

        t_roi_start = time.perf_counter()
        if external_roi_box is not None:
            ex, ey, ew, eh = [float(v) for v in external_roi_box]
            sx = target_w / float(orig_w)
            sy = target_h / float(orig_h)
            roi_box = [
                max(0.0, ex * sx),
                max(0.0, ey * sy),
                max(8.0, ew * sx),
                max(8.0, eh * sy),
            ]
            roi_source = "external_pose_roi"
        elif self.pre_processor.body_detector is not None:
            roi_box, _ = self.pre_processor.get_roi_box(frames_ds)
            roi_source = f"yolov8_{self.infant_region.lower()}"
        else:
            roi_box = [0.0, 0.0, float(target_w), float(target_h)]
            roi_source = "full_frame_fallback"
        roi_ms = (time.perf_counter() - t_roi_start) * 1000.0

        cropped = self.pre_processor.crop_infant_boxes(frames_ds, roi_box)

        t_flow_start = time.perf_counter()
        raw_flow = self.pre_processor.run_optical_flow(cropped)
        flow_ms = (time.perf_counter() - t_flow_start) * 1000.0

        norm_frames = self.pre_processor._normalize_frames(cropped)
        norm_flow = self.pre_processor._normalize_flow(raw_flow)
        rs_frames, rs_flow = self.pre_processor._resize_frames(
            norm_frames,
            self.preprocess_config["DOWNSAMPLE_SIZE_BEFORE_TRAINING"],
            norm_flow,
        )
        rs_frames = self.pre_processor._ensure_three_channels(rs_frames)
        packed = np.concatenate([rs_flow, rs_frames], axis=-1)  # (T, 96, 96, 6)
        tensor_x = torch.from_numpy(
            np.ascontiguousarray(np.transpose(packed, (0, 3, 1, 2)), dtype=np.float32)
        )

        t_model_start = time.perf_counter()
        preds_chunks: list[torch.Tensor] = []
        with torch.no_grad():
            for i in range(0, tensor_x.shape[0], self.batch_size):
                xb = tensor_x[i : i + self.batch_size].to(self.device, non_blocking=True)
                preds_chunks.append(self.model(xb).detach().cpu())
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        model_ms = (time.perf_counter() - t_model_start) * 1000.0

        pred_diff = torch.cat(preds_chunks, dim=0).reshape(-1)
        fs_int = max(1, int(round(fps)))
        filtered_waveform, official_rr_bpm = self.post_processor.post_process(
            pred_diff,
            fs=fs_int,
            diff_flag=True,
            infant_flag=True,
            use_bandpass=True,
            eval_method="FFT",
        )
        filtered_waveform = np.asarray(filtered_waveform, dtype=np.float32).reshape(-1)
        full_rr_bpm, full_conf = _compute_spectral_rr_and_confidence(
            filtered_waveform, fs=float(fps), band_hz=self.band_hz
        )
        if not np.isfinite(full_rr_bpm):
            full_rr_bpm = float(official_rr_bpm)

        total_ms = (time.perf_counter() - t0) * 1000.0

        # Construction des payloads Pole 3 par fenetre glissante
        n_frames = len(filtered_waveform)
        win_frames = min(n_frames, max(10, int(round(window_sec * fps))))
        step_frames = max(1, int(round(stride_sec * fps)))
        starts = list(range(0, max(1, n_frames - win_frames + 1), step_frames))
        if not starts:
            starts = [0]

        per_window_model_ms = model_ms * (win_frames / max(n_frames, 1))
        payloads: list[dict[str, Any]] = []
        for s_idx in starts:
            e_idx = min(n_frames, s_idx + win_frames)
            w_sig = filtered_waveform[s_idx:e_idx]
            w_flow = raw_flow[s_idx:e_idx]
            w_rr, w_conf = _compute_spectral_rr_and_confidence(w_sig, fs=float(fps), band_hz=self.band_hz)
            if not np.isfinite(w_rr):
                w_rr = float(official_rr_bpm)
            motion_metrics = _compute_motion_metrics(w_flow, fps=float(fps), roi_w=float(roi_box[2]))
            payload: dict[str, Any] = {
                "contract_version": self.contract["contract_version"],
                "recording_id": str(recording_id),
                "subject_id": str(subject_id),
                "window_start_sec": float(s_idx / fps),
                "window_end_sec": float(e_idx / fps),
                "abnormal_motion_prob": 0.0,
                "abnormal_motion_label": 0,
                "motion_metrics": motion_metrics,
                "resp_rate_bpm": float(w_rr),
                "resp_activity_prob": float(w_conf),
                "alert_trigger": False,
                "alert_reasons": [],
                "inference_latency_ms": float(per_window_model_ms),
                # Metadonnees supplementaires pour la fusion multi-poles
                "resp_confidence": float(w_conf),
                "roi_source": roi_source,
                "roi_box_320x180": [float(v) for v in roi_box],
                "model_backend": f"air400_deepphys_{self.of_method}_{self.infant_region.lower()}",
                "alert_validation_status": "NOT_VALIDATED_CLINICAL_STANDALONE",
            }
            errs = validate_pole3_payload(payload, self.contract)
            if errs:
                raise ValueError(f"Payload Pole 3 invalide : {errs}")
            payloads.append(payload)

        return {
            "recording_id": str(recording_id),
            "subject_id": str(subject_id),
            "fps": float(fps),
            "num_frames": int(n_frames),
            "duration_sec": float(n_frames / fps),
            "official_rr_bpm": float(official_rr_bpm),
            "resp_rate_bpm": float(full_rr_bpm),
            "resp_confidence": float(full_conf),
            "roi_source": roi_source,
            "roi_box_320x180": [float(v) for v in roi_box],
            "latency_ms": {
                "total_video_ms": float(total_ms),
                "roi_ms": float(roi_ms),
                "optical_flow_ms": float(flow_ms),
                "deepphys_forward_ms": float(model_ms),
                "deepphys_per_frame_ms": float(model_ms / max(n_frames, 1)),
            },
            "pred_waveform": filtered_waveform,
            "pole3_payloads": payloads,
        }

    def predict_video(
        self,
        video_path: str | Path,
        recording_id: Optional[str] = None,
        subject_id: str = "unknown_subject",
        window_sec: float = 30.0,
        stride_sec: float = 5.0,
        external_roi_box: Optional[Sequence[float]] = None,
    ) -> dict[str, Any]:
        """Lit un fichier video et lance `predict_frames`."""
        vp = Path(video_path)
        frames_rgb, fps = _read_video_rgb(vp)
        rec_id = recording_id or vp.stem
        return self.predict_frames(
            frames_rgb=frames_rgb,
            fps=fps,
            recording_id=rec_id,
            subject_id=subject_id,
            window_sec=window_sec,
            stride_sec=stride_sec,
            external_roi_box=external_roi_box,
        )
