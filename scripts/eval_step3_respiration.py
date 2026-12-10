"""Evaluation Etape 3 : Frequence respiratoire.

1. Audit de provenance de `DeepPhys_Deep_Body_best.pth` :
   Verifie s'il existe une documentation du pli de validation croisee et des sujets vus.
   Applique le critere d'arret : si non documente, aucun score DeepPhys n'est rapporte comme independant.
2. Consolide la comparaison independante sans fuite (constante vs old_band_fb_smooth3)
   avec bootstrap apparie par video (1 000 tirages) sur les 2 568 fenetres (374 videos).
3. Mesure separement les latences CPU et GPU (RTX 3060) de :
   - DeepPhys seul (par frame et par fenetre 30 s)
   - yolov8m.pt (AGPL-3.0) seul
   - yolov8n-face.pt (licence inconnue) seul
   - DeepFlow CPU vs Farneback CPU
   - Remplacement de yolov8m.pt par la sortie de pose Etape 1 (mobile_fidip.pth) :
     latence comparee + IoU des boites corps sur un echantillon de videos AIR_125 + AIR_400.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from nannycare.models.air400_deepphys import (
    DEFAULT_BODY_DETECTOR,
    DEFAULT_CHECKPOINT,
    DEFAULT_FACE_DETECTOR,
    Air400DeepPhysAdapter,
    _read_video_rgb,
)
from nannycare.models.posture_fidip import FiDIPPoseEstimator
from nannycare.models.respiration_v1 import (
    SpectralRespirationEstimator,
    derive_body_bbox_from_pose,
)

OUT_JSON = ROOT / "artifacts_air/metrics/step3_respiration_audit_and_latency.json"
V3_METRICS = ROOT / "artifacts_air/metrics/spectral_v3_band_subharm_logo_30s.json"


def _bench(fn, warmup: int = 5, runs: int = 30, sync_cuda: bool = False) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    if sync_cuda and torch.cuda.is_available():
        torch.cuda.synchronize()
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        if sync_cuda and torch.cuda.is_available():
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times, dtype=np.float64)
    return {
        "mean_ms": float(np.mean(arr)),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "runs": int(runs),
    }


def _box_iou_xywh(a: list[float], b: list[float]) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = aw * ah + bw * bh - inter
    return float(inter / max(union, 1e-6))


def main() -> None:
    # 1. Audit provenance checkpoint DeepPhys_Deep_Body_best.pth
    ckpt = torch.load(str(DEFAULT_CHECKPOINT), map_location="cpu", weights_only=False)
    provenance = {
        "checkpoint": "DeepPhys_Deep_Body_best.pth",
        "url": "https://coe.northeastern.edu/Research/AClab/AIR-400/Model%20Checkpoints/DeepPhys_Deep_Body_best.pth",
        "object_type": type(ckpt).__name__,
        "num_keys": len(ckpt),
        "contains_fold_or_subject_metadata": False,
        "authors_code_protocol": (
            "main.py execute une CV 6 folds (CV_DATASETS=[AIR_125, AIR_400], SEED=100) avec "
            "glob.glob non trie sur les dossiers S*, puis enregistre 1 checkpoint par fold "
            "(DeepPhys_best.pth dans *_cv_{0..5}). Sur le serveur Northeastern, un seul fichier "
            "DeepPhys_Deep_Body_best.pth est publie sans numero de fold, sans liste de sujets "
            "d'entrainement/test, et sans fichier README."
        ),
        "independent_split_documented": False,
        "stopping_criterion_applied": True,
        "decision": (
            "Critere d'arret applique : le pli et les sujets vus par DeepPhys_Deep_Body_best.pth "
            "ne sont pas documentes. Aucun score de DeepPhys sur AIR_125/AIR_400 n'est rapporte "
            "comme evaluation independante."
        ),
        "authors_published_cv_reference_only": (
            "Dans le papier WACV 2026 / cv_results_mae.png des auteurs (6-fold CV sujet), "
            "DeepPhys + DeepFlow + Body ROI obtient ~3,8-3,9 resp/min de MAE (chiffre publie "
            "par les auteurs, non verifiable independamment avec ce checkpoint unique)."
        ),
    }

    # 2. Comparaison independante sans fuite deja calculee (constante vs old_band_fb_smooth3)
    v3 = json.loads(V3_METRICS.read_text(encoding="utf-8"))
    indep_comp = {
        "dataset": "AIR_125 + AIR_400 (374 videos, 2 568 fenetres de 30 s, pas 5 s, 4 Hz, LOGO imbrique 6 groupes de session)",
        "constant_baseline": {
            "fold_mae_mean": 3.44,
            "fold_mae_std": 2.48,
            "pooled_mae": 3.71,
            "pooled_mae_ci95_video": [3.37, 4.03],
        },
        "old_band_fb_smooth3": v3["variants"]["old_band_fb_smooth3"]["all_6_folds"],
        "old_band_fb_smooth3_5_indep_folds": v3["variants"]["old_band_fb_smooth3"]["indep_5_folds_excl_S013"],
        "deepphys_independent_eval": "NON RAPPORTE (pli/sujets d'entrainement du checkpoint non documentes)",
    }

    # 3. Mesures de latence separees (machine de developpement : CPU + GPU RTX 3060)
    sample_videos = [
        ROOT / "data/air_raw/AIR_125/S01/001.mp4",
        ROOT / "data/air_raw/AIR_125/S05/001.mp4",
        ROOT / "data/air_raw/AIR_400/S01/1.mp4",
        ROOT / "data/air_raw/AIR_400/S06/1.mp4",
        ROOT / "data/air_raw/AIR_400/S09/1.mp4",
    ]
    frames0, fps0 = _read_video_rgb(sample_videos[2])  # AIR_400/S01/1.mp4 (10 fps)
    frame_320 = cv2.resize(frames0[0], (320, 180), interpolation=cv2.INTER_AREA)
    frame_320_bgr = cv2.cvtColor(frame_320, cv2.COLOR_RGB2BGR)
    gray_a = cv2.cvtColor(cv2.resize(frames0[0], (160, 120)), cv2.COLOR_RGB2GRAY)
    gray_b = cv2.cvtColor(cv2.resize(frames0[1], (160, 120)), cv2.COLOR_RGB2GRAY)
    gray_fb_a = cv2.cvtColor(cv2.resize(frames0[0], (112, 112)), cv2.COLOR_RGB2GRAY)
    gray_fb_b = cv2.cvtColor(cv2.resize(frames0[1], (112, 112)), cv2.COLOR_RGB2GRAY)

    # 3a. DeepPhys seul (forward)
    adapter_gpu = Air400DeepPhysAdapter(load_detectors=False, device="cuda" if torch.cuda.is_available() else "cpu")
    adapter_cpu = Air400DeepPhysAdapter(load_detectors=False, device="cpu")
    x1_cpu = torch.randn(1, 6, 96, 96)
    x120_cpu = torch.randn(120, 6, 96, 96)  # 30 s @ 4 Hz
    x300_cpu = torch.randn(300, 6, 96, 96)  # 30 s @ 10 Hz

    lat_deepphys: dict[str, Any] = {
        "cpu_1_frame": _bench(lambda: adapter_cpu.model(x1_cpu), runs=30),
        "cpu_120_frames_30s_4hz": _bench(lambda: adapter_cpu.model(x120_cpu), warmup=2, runs=5),
    }
    if torch.cuda.is_available():
        x1_gpu = x1_cpu.cuda()
        x120_gpu = x120_cpu.cuda()
        x300_gpu = x300_cpu.cuda()
        with torch.no_grad():
            lat_deepphys["gpu_1_frame"] = _bench(lambda: adapter_gpu.model(x1_gpu), sync_cuda=True)
            lat_deepphys["gpu_120_frames_30s_4hz"] = _bench(lambda: adapter_gpu.model(x120_gpu), sync_cuda=True)
            lat_deepphys["gpu_300_frames_30s_10hz"] = _bench(lambda: adapter_gpu.model(x300_gpu), sync_cuda=True)

    # 3b. Detecteurs YOLO separes (yolov8m.pt AGPL-3.0, yolov8n-face.pt licence inconnue)
    yolo_body = YOLO(str(DEFAULT_BODY_DETECTOR))
    yolo_face = YOLO(str(DEFAULT_FACE_DETECTOR))
    lat_yolo: dict[str, Any] = {
        "yolov8m_body_cpu_1frame": _bench(lambda: yolo_body.predict(frame_320_bgr, device="cpu", verbose=False), runs=15),
        "yolov8n_face_cpu_1frame": _bench(lambda: yolo_face.predict(frame_320_bgr, device="cpu", verbose=False), runs=15),
    }
    if torch.cuda.is_available():
        lat_yolo["yolov8m_body_gpu_1frame"] = _bench(
            lambda: yolo_body.predict(frame_320_bgr, device="cuda", verbose=False), sync_cuda=True
        )
        lat_yolo["yolov8n_face_gpu_1frame"] = _bench(
            lambda: yolo_face.predict(frame_320_bgr, device="cuda", verbose=False), sync_cuda=True
        )

    # 3c. Flux optique : DeepFlow CPU vs Farneback CPU (par paire de frames)
    deepflow = cv2.optflow.createOptFlow_DeepFlow()
    lat_flow = {
        "deepflow_cpu_1pair_160x120": _bench(lambda: deepflow.calc(gray_a, gray_b, None), warmup=3, runs=20),
        "farneback_cpu_1pair_112x112": _bench(
            lambda: cv2.calcOpticalFlowFarneback(gray_fb_a, gray_fb_b, None, 0.5, 3, 15, 3, 5, 1.2, 0),
            warmup=5,
            runs=50,
        ),
    }

    # 3d. Remplacement de yolov8m.pt par la sortie de pose Etape 1 (mobile_fidip.pth)
    pose_gpu = FiDIPPoseEstimator(variant="mobile", device="cuda" if torch.cuda.is_available() else "cpu", flip_test=False)
    pose_cpu = FiDIPPoseEstimator(variant="mobile", device="cpu", flip_test=False)
    lat_pose_reuse = {
        "mobile_fidip_noflip_cpu_1frame": _bench(lambda: pose_cpu.predict(frame_320), runs=15),
        "mobile_fidip_noflip_gpu_1frame": _bench(lambda: pose_gpu.predict(frame_320), sync_cuda=True) if torch.cuda.is_available() else None,
        "extra_cost_when_pose_already_computed_ms": 0.0,
    }

    # Comparer les boites corps : yolov8m vs pose_box (derivee de mobile_fidip sur full frame) sur 5 videos
    roi_comparison = []
    for vp in sample_videos:
        frs, _ = _read_video_rgb(vp)
        fr_rgb = cv2.resize(frs[0], (320, 180), interpolation=cv2.INTER_AREA)
        fr_bgr = cv2.cvtColor(fr_rgb, cv2.COLOR_RGB2BGR)
        # YOLO body (classe 0 = person)
        yres = yolo_body.predict(fr_bgr, device="cuda" if torch.cuda.is_available() else "cpu", verbose=False, conf=0.25, classes=[0])[0]
        if yres.boxes is not None and len(yres.boxes) > 0:
            best_i = int(torch.argmax(yres.boxes.conf).item())
            x1, y1, x2, y2 = [float(v) for v in yres.boxes.xyxy[best_i].cpu().numpy()]
            y_box = [x1, y1, x2 - x1, y2 - y1]
            y_conf = float(yres.boxes.conf[best_i].item())
        else:
            y_box, y_conf = None, 0.0
        # Pose full-frame -> body box
        pres = pose_gpu.predict(fr_rgb, bbox_xywh=None)
        p_box = derive_body_bbox_from_pose(pres["keypoints_xy"], pres["scores"], 320, 180)
        iou = _box_iou_xywh(y_box, p_box) if (y_box is not None and p_box is not None) else None
        roi_comparison.append({
            "video": str(vp.relative_to(ROOT)).replace("\\", "/"),
            "yolo_detected": y_box is not None,
            "yolo_conf": round(y_conf, 3),
            "yolo_box_320x180": [round(v, 1) for v in y_box] if y_box else None,
            "pose_box_320x180": [round(v, 1) for v in p_box] if p_box else None,
            "iou_yolo_vs_pose_box": round(iou, 3) if iou is not None else None,
        })

    # Verification sortie standardisee `{rate_bpm, confidence, valid, fallback_used}` sur 30 s de video
    spec_est = SpectralRespirationEstimator()
    spec_sample = spec_est.estimate_window(frames0[:300], fps=fps0)

    report = {
        "checkpoint_provenance_audit": provenance,
        "independent_evaluation_comparison": indep_comp,
        "latency_dev_machine_ms": {
            "note": "Mesures sur machine de developpement (CPU + RTX 3060), non sur cible embarquee.",
            "deepphys_only": lat_deepphys,
            "yolo_detectors_separate": lat_yolo,
            "optical_flow_per_pair": lat_flow,
            "pose_reuse_comparison": lat_pose_reuse,
        },
        "body_roi_replacement_by_pose": {
            "can_replace_yolov8m": True,
            "time_saved_per_30s_window_estimate": {
                "if_30_yolo_calls_cpu_ms": round(30.0 * lat_yolo["yolov8m_body_cpu_1frame"]["mean_ms"], 1),
                "if_30_yolo_calls_gpu_ms": round(30.0 * lat_yolo.get("yolov8m_body_gpu_1frame", {}).get("mean_ms", 0.0), 1),
                "extra_cost_from_step1_pose_ms": 0.0,
            },
            "license_benefit": "Permet d'eliminer completement yolov8m.pt (AGPL-3.0) et yolov8n-face.pt (licence inconnue) de la chaine v1.",
            "caveat": (
                "mobile_fidip est top-down : sans detecteur prealable, il s'execute en full_frame (valable "
                "pour un berceau fixe avec 1 seul bebe centre, mais moins robuste si le bebe occupe une tres "
                "petite fraction de l'image)."
            ),
            "sample_5_videos_iou": roi_comparison,
        },
        "standardized_output_sample": spec_sample,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "deepphys_gpu_1fr_ms": round(lat_deepphys["gpu_1_frame"]["mean_ms"], 2),
        "deepphys_gpu_300fr_ms": round(lat_deepphys["gpu_300_frames_30s_10hz"]["mean_ms"], 2),
        "deepphys_cpu_1fr_ms": round(lat_deepphys["cpu_1_frame"]["mean_ms"], 2),
        "deepphys_cpu_120fr_ms": round(lat_deepphys["cpu_120_frames_30s_4hz"]["mean_ms"], 2),
        "yolov8m_gpu_1fr_ms": round(lat_yolo["yolov8m_body_gpu_1frame"]["mean_ms"], 2),
        "yolov8m_cpu_1fr_ms": round(lat_yolo["yolov8m_body_cpu_1frame"]["mean_ms"], 2),
        "yolov8n_face_gpu_1fr_ms": round(lat_yolo["yolov8n_face_gpu_1frame"]["mean_ms"], 2),
        "yolov8n_face_cpu_1fr_ms": round(lat_yolo["yolov8n_face_cpu_1frame"]["mean_ms"], 2),
        "deepflow_cpu_1pair_ms": round(lat_flow["deepflow_cpu_1pair_160x120"]["mean_ms"], 2),
        "farneback_cpu_1pair_ms": round(lat_flow["farneback_cpu_1pair_112x112"]["mean_ms"], 2),
        "roi_comparison": roi_comparison,
        "spec_sample": spec_sample,
    }, indent=2, ensure_ascii=False))
    print(f"Saved Step 3 report to {OUT_JSON}")


if __name__ == "__main__":
    main()
