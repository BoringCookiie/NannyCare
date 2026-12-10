"""Pipeline v1 unifie (Posture + Visage + Respiration) sans fusion ni seuils d'alerte.

Produit des enregistrements horodates strictement conformes a `docs/interfaces_v1.md` :
- timestamp
- posture : {classe, classe_checkpoint, probabilites, confiance, valid}
- visage : {reperes_68, score_par_repere, couvert, confiance, valid}
- respiration : {rate_bpm, confidence, valid, fallback_used}

Utilise uniquement des poids officiels des auteurs (jamais « notre modele »),
100 % local, sans cloud, et reutilise la pose de la section 1 pour fournir le ROI
corps et visage sans recourir a yolov8m.pt (AGPL-3.0) ni yolov8n-face.pt (licence inconnue).
"""
from __future__ import annotations

import time
from collections import deque
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import torch

from nannycare.models.face_infanface import (
    InfAnFaceLandmarkEstimator,
    estimate_face_box_from_pose,
)
from nannycare.models.posture_fidip import (
    POSTURE_CHECKPOINT_CLASSES,
    FiDIPPoseEstimator,
    InfantPostureClassifier,
)
from nannycare.models.respiration_v1 import (
    DeepPhysRespirationEstimator,
    SpectralRespirationEstimator,
    derive_body_bbox_from_pose,
)


def _lat_summary(vals: list[float]) -> dict[str, Any]:
    if not vals:
        return {"mean_ms": None, "p50_ms": None, "p95_ms": None, "n": 0}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean_ms": round(float(np.mean(arr)), 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "n": int(arr.size),
    }


def validate_v1_record(rec: dict[str, Any]) -> list[str]:
    """Verifie qu'un enregistrement horodate respecte le contrat `docs/interfaces_v1.md`."""
    errs: list[str] = []
    for k in ("timestamp", "posture", "visage", "respiration"):
        if k not in rec:
            errs.append(f"cle racine manquante : {k}")
    if errs:
        return errs

    if not isinstance(rec["timestamp"], (int, float)) or not np.isfinite(rec["timestamp"]):
        errs.append("timestamp invalide")

    p = rec["posture"]
    for k in ("classe", "probabilites", "confiance", "valid"):
        if k not in p:
            errs.append(f"posture.{k} manquant")
    if "valid" in p and not isinstance(p["valid"], bool):
        errs.append("posture.valid doit etre bool")
    if "confiance" in p and not (0.0 <= float(p["confiance"]) <= 1.0):
        errs.append("posture.confiance hors [0, 1]")

    v = rec["visage"]
    for k in ("reperes_68", "score_par_repere", "couvert", "confiance", "valid"):
        if k not in v:
            errs.append(f"visage.{k} manquant")
    if "reperes_68" in v and len(v["reperes_68"]) != 68:
        errs.append(f"visage.reperes_68 doit contenir 68 points (recu {len(v['reperes_68'])})")
    if "score_par_repere" in v and len(v["score_par_repere"]) != 68:
        errs.append(f"visage.score_par_repere doit contenir 68 scores (recu {len(v['score_par_repere'])})")
    if "couvert" in v and not isinstance(v["couvert"], bool):
        errs.append("visage.couvert doit etre bool")
    if "valid" in v and not isinstance(v["valid"], bool):
        errs.append("visage.valid doit etre bool")

    r = rec["respiration"]
    for k in ("rate_bpm", "confidence", "valid", "fallback_used"):
        if k not in r:
            errs.append(f"respiration.{k} manquant")
    if "valid" in r and not isinstance(r["valid"], bool):
        errs.append("respiration.valid doit etre bool")
    if "fallback_used" in r and not isinstance(r["fallback_used"], bool):
        errs.append("respiration.fallback_used doit etre bool")
    if "confidence" in r and not (0.0 <= float(r["confidence"]) <= 1.0):
        errs.append("respiration.confidence hors [0, 1]")
    return errs


class NannycareV1Pipeline:
    """Orchestrateur v1 (Pose + Posture + Visage + Respiration), sans fusion ni alertes."""

    def __init__(
        self,
        pose_variant: str = "mobile",
        pose_flip_test: bool = False,
        resp_backend: str = "spectral_old_band",
        resp_roi_mode: str = "central_50pct",
        resp_config_path: Optional[str | Path] = None,
        device: Optional[str] = None,
        cover_threshold: float = 0.17,
    ) -> None:
        if resp_roi_mode not in ("central_50pct", "pose_body_unvalidated"):
            raise ValueError(
                f"resp_roi_mode attendu 'central_50pct' ou 'pose_body_unvalidated', recu {resp_roi_mode!r}"
            )
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.pose_variant = pose_variant
        self.pose_flip_test = bool(pose_flip_test)
        self.resp_backend = resp_backend
        self.resp_roi_mode = resp_roi_mode

        self.pose_estimator = FiDIPPoseEstimator(
            variant=pose_variant,
            device=self.device,
            flip_test=self.pose_flip_test,
        )
        self.posture_classifier = InfantPostureClassifier(device=self.device)
        self.face_estimator = InfAnFaceLandmarkEstimator(
            variant="r90jt",
            device=self.device,
            cover_threshold=cover_threshold,
        )
        if resp_backend == "spectral_old_band":
            self.resp_estimator: Any = (
                SpectralRespirationEstimator(config_path=resp_config_path)
                if resp_config_path is not None
                else SpectralRespirationEstimator()
            )
        elif resp_backend == "deepphys":
            self.resp_estimator = DeepPhysRespirationEstimator(
                of_method="deep",
                load_detectors=False,  # sans yolov8m.pt (AGPL-3.0)
                device=self.device,
            )
        else:
            raise ValueError(f"resp_backend inconnu : {resp_backend}")

    def _sync_if_cuda(self) -> None:
        if self.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()

    def process_frame_and_buffer(
        self,
        frame_rgb: Optional[np.ndarray],
        timestamp_sec: float,
        resp_buffer_rgb: Optional[np.ndarray] = None,
        resp_fps: float = 4.0,
        run_respiration: bool = False,
    ) -> tuple[dict[str, Any], dict[str, float]]:
        """Traite une frame (posture + visage) et optionnellement une fenetre respiratoire."""
        timings: dict[str, float] = {}

        # 1. Pose
        self._sync_if_cuda()
        t0 = time.perf_counter()
        pose_out = self.pose_estimator.predict(frame_rgb, bbox_xywh=None)
        self._sync_if_cuda()
        timings["pose_ms"] = (time.perf_counter() - t0) * 1000.0

        # 2. Classification de posture
        self._sync_if_cuda()
        t0 = time.perf_counter()
        if pose_out["valid"]:
            posture_raw = self.posture_classifier.predict(pose_out["keypoints_xy"], pose_out["scores"])
        else:
            posture_raw = {
                "classe": "inconnue",
                "classe_checkpoint": None,
                "probabilites": {c: 0.0 for c in POSTURE_CHECKPOINT_CLASSES},
                "confiance": 0.0,
                "valid": False,
            }
        self._sync_if_cuda()
        timings["posture_clf_ms"] = (time.perf_counter() - t0) * 1000.0

        posture_dict = {
            "classe": str(posture_raw["classe"]),
            "classe_checkpoint": posture_raw["classe_checkpoint"],
            "probabilites": {k: round(float(v), 4) for k, v in posture_raw["probabilites"].items()},
            "confiance": round(float(posture_raw["confiance"]), 4),
            "valid": bool(posture_raw["valid"]),
        }

        # 3. Visage (ROI derivee de la pose pour eviter yolov8n-face.pt)
        self._sync_if_cuda()
        t0 = time.perf_counter()
        if pose_out["valid"] and frame_rgb is not None:
            h, w = frame_rgb.shape[:2]
            face_box = estimate_face_box_from_pose(pose_out["keypoints_xy"], pose_out["scores"], w, h)
            if face_box is not None:
                face_raw = self.face_estimator.predict(frame_rgb, bbox_xywh=face_box)
            else:
                face_raw = None
        else:
            face_raw = None
        self._sync_if_cuda()
        timings["visage_ms"] = (time.perf_counter() - t0) * 1000.0

        if face_raw is None:
            visage_dict = {
                "reperes_68": [[0.0, 0.0]] * 68,
                "score_par_repere": [0.0] * 68,
                "couvert": False,
                "confiance": 0.0,
                "valid": False,
            }
        else:
            visage_dict = {
                "reperes_68": [[round(float(x), 2), round(float(y), 2)] for x, y in face_raw["reperes_68"]],
                "score_par_repere": [round(float(s), 4) for s in face_raw["scores_reperes"]],
                "couvert": bool(face_raw["couvert"]),
                "confiance": round(float(face_raw["confiance"]), 4),
                "valid": bool(face_raw["valid"]),
            }

        # 4. Respiration (sur fenetre glissante si prete)
        # Par defaut (`central_50pct`) : roi_box_xywh=None (ROI centrale 50 %, identique a l'evaluation LOGO).
        # Option explicite `pose_body_unvalidated` : ROI corps derivee de la pose (NON VALIDEE en LOGO).
        if run_respiration and resp_buffer_rgb is not None and len(resp_buffer_rgb) >= 16:
            body_box = None
            if self.resp_roi_mode == "pose_body_unvalidated" and pose_out["valid"] and frame_rgb is not None:
                body_box = derive_body_bbox_from_pose(
                    pose_out["keypoints_xy"], pose_out["scores"], frame_rgb.shape[1], frame_rgb.shape[0]
                )
            self._sync_if_cuda()
            t0 = time.perf_counter()
            resp_raw = self.resp_estimator.estimate_window(resp_buffer_rgb, fps=resp_fps, roi_box_xywh=body_box)
            self._sync_if_cuda()
            timings["respiration_window_ms"] = (time.perf_counter() - t0) * 1000.0
            resp_dict = {
                "rate_bpm": round(float(resp_raw["rate_bpm"]), 2) if resp_raw["rate_bpm"] is not None else None,
                "confidence": round(float(resp_raw["confidence"]), 4),
                "valid": bool(resp_raw["valid"]),
                "fallback_used": bool(resp_raw["fallback_used"]),
            }
        else:
            resp_dict = {
                "rate_bpm": None,
                "confidence": 0.0,
                "valid": False,
                "fallback_used": True,
            }

        record = {
            "timestamp": round(float(timestamp_sec), 3),
            "posture": posture_dict,
            "visage": visage_dict,
            "respiration": resp_dict,
        }
        errs = validate_v1_record(record)
        if errs:
            raise ValueError(f"Record v1 non conforme : {errs}")
        return record, timings

    def run_video(
        self,
        video_path: str | Path,
        sample_hz: float = 1.0,
        resp_fps: float = 4.0,
        resp_window_sec: float = 30.0,
        resp_stride_sec: float = 5.0,
        max_sec: Optional[float] = None,
    ) -> dict[str, Any]:
        """Execute le pipeline complet sur une video et retourne le JSON horodate + latences module par module."""
        vp = Path(video_path)
        cap = cv2.VideoCapture(str(vp))
        if not cap.isOpened():
            raise FileNotFoundError(f"Impossible d'ouvrir la video : {vp}")
        fps_src = float(cap.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(fps_src) or fps_src <= 0:
            fps_src = 10.0

        if hasattr(self.resp_estimator, "reset_state"):
            self.resp_estimator.reset_state()

        resp_step_frames = max(1, int(round(fps_src / resp_fps)))
        eff_resp_fps = fps_src / float(resp_step_frames)
        resp_buf_len = max(16, int(round(resp_window_sec * eff_resp_fps)))
        resp_buffer: deque[np.ndarray] = deque(maxlen=resp_buf_len)

        sample_step_frames = max(1, int(round(fps_src / sample_hz)))
        next_resp_time = resp_window_sec - 1e-6

        lat_read, lat_pose, lat_post, lat_face, lat_resp = [], [], [], [], []
        lat_total_no_resp, lat_total_with_resp = [], []
        records: list[dict[str, Any]] = []

        frame_idx = 0
        while True:
            t_r0 = time.perf_counter()
            ok, frame_bgr = cap.read()
            if not ok:
                break
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            read_ms = (time.perf_counter() - t_r0) * 1000.0
            lat_read.append(read_ms)

            ts = frame_idx / fps_src
            if max_sec is not None and ts > max_sec + 1e-6:
                break

            if frame_idx % resp_step_frames == 0:
                resp_buffer.append(frame_rgb)

            is_sample = (frame_idx % sample_step_frames == 0)
            do_resp = (len(resp_buffer) >= resp_buf_len) and (ts >= next_resp_time)

            if is_sample or do_resp:
                buf_arr = np.stack(list(resp_buffer), axis=0) if do_resp else None
                rec, tm = self.process_frame_and_buffer(
                    frame_rgb=frame_rgb,
                    timestamp_sec=ts,
                    resp_buffer_rgb=buf_arr,
                    resp_fps=eff_resp_fps,
                    run_respiration=do_resp,
                )
                records.append(rec)
                lat_pose.append(tm["pose_ms"])
                lat_post.append(tm["posture_clf_ms"])
                lat_face.append(tm["visage_ms"])
                step_no_resp = read_ms + tm["pose_ms"] + tm["posture_clf_ms"] + tm["visage_ms"]
                lat_total_no_resp.append(step_no_resp)
                if do_resp and "respiration_window_ms" in tm:
                    lat_resp.append(tm["respiration_window_ms"])
                    lat_total_with_resp.append(step_no_resp + tm["respiration_window_ms"])
                    next_resp_time = ts + resp_stride_sec - 1e-6

            frame_idx += 1

        cap.release()
        return {
            "schema_version": "nannycare_v1_common_interface",
            "video_path": str(vp),
            "fps_source": round(fps_src, 3),
            "num_frames_read": int(frame_idx),
            "device": self.device,
            "models_used": {
                "pose": f"{self.pose_variant}_fidip.pth (poids des auteurs, flip_test={self.pose_flip_test})",
                "posture": "kpts_ckpt.pth (poids des auteurs, 4 classes : Supine/Prone/Sitting/Standing, sans classe cote)",
                "visage": "hrnet-r90jt.pth (poids des auteurs ; regle couvert validee sur occlusions synthetiques uniquement)",
                "respiration": (
                    f"old_band_fb_smooth3 (estimateur spectral fige, roi_mode={self.resp_roi_mode}, "
                    f"config_sha256={getattr(self.resp_estimator, 'config_sha256', 'n/a')[:12]})"
                    if self.resp_backend == "spectral_old_band"
                    else f"DeepPhys_Deep_Body_best.pth (poids des auteurs, non evalue de facon independante, roi_mode={self.resp_roi_mode})"
                ),
            },
            "fusion_and_alerts_policy": "Aucune fusion ni aucun seuil d'alerte dans ce script. Signal secondaire, 30 s d'historique requis, ne declenche pas d'alerte seul.",
            "latency_dev_machine_ms": {
                "note": "Mesure sur la machine de developpement, NON sur la cible embarquee.",
                "lecture_frame": _lat_summary(lat_read),
                "pose": _lat_summary(lat_pose),
                "posture_classifier": _lat_summary(lat_post),
                "visage": _lat_summary(lat_face),
                "respiration_window": _lat_summary(lat_resp),
                "total_frame_step_no_resp": _lat_summary(lat_total_no_resp),
                "total_step_with_resp_window": _lat_summary(lat_total_with_resp),
            },
            "records": records,
        }
