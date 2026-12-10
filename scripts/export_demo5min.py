"""Export hors ligne de la demonstration 5 minutes (ou extrait 20 s avec --preview).

Regles strictes :
- Aucun modele, seuil ou regle d'alerte modifie.
- Inference sur frames ORIGINALES non floutees (apres injection eventuelle d'un patch nez+bouche
  ou d'une image fixe).
- Pose & visage a 5 Hz (superposition fluide interpolee cote client) ; posture, visage couvert,
  respiration et alertes a 1 Hz.
- Respiration : fenetre 30 s toutes les 5 s, memoire remise a zero a chaque coupure AIR ;
  signal 1D de mouvement filtre (4 Hz) exporte sans modifier l'estimateur.
- Video : MP4 H.264 1280x720, 15 fps, sans audio, visages floutes par defaut avec repli obligatoire,
  filigrane SIMULE sur segments injectes, marqueurs de coupure sans fondu.
- Version non floutee UNIQUEMENT avec --no-blur (*_NON_FLOUTE.mp4), jamais produite par defaut.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import cv2
import numpy as np
import torch

from nannycare.alerts_v0 import DEFAULT_ALERTS_CONFIG, evaluate_alerts, load_alerts_v0_config
from nannycare.demo5min_v0 import (
    DEFAULT_DEMO5MIN_CONFIG,
    annotate_demo5min_events,
    apply_pose_based_covered_face_patch,
    chapter_at_time,
    compute_experimental_face_ratios,
    draw_watermark_and_cut_marker,
    extract_filtered_motion_4hz_segment,
    load_demo5min_config,
    validate_no_injection_overlaps_cut,
    verify_demo5min_outputs,
)
from nannycare.demo_export_v0 import (
    apply_face_blur_and_measure,
    compute_face_blur_box,
    letterbox_frame_rgb,
    normalize_face_landmarks,
    normalize_pose_keypoints,
    resolve_blur_box_with_fallback,
    summarize_blur_measurements,
    write_h264_mp4,
)
from nannycare.models.face_infanface import estimate_face_box_from_pose
from nannycare.models.respiration_v1 import DEFAULT_RESPIRATION_CONFIG, load_respiration_v1_config
from nannycare.pipeline_v1 import NannycareV1Pipeline
from nannycare.signal_utils import detect_breath_peaks, window_resp_rate_from_peaks


def _map_box_to_letterbox(box_src: list[int] | None, lb: dict[str, float | int]) -> list[int] | None:
    if box_src is None:
        return None
    sc = float(lb["scale"])
    px, py = float(lb["pad_x"]), float(lb["pad_y"])
    return [
        int(np.floor(box_src[0] * sc + px)),
        int(np.floor(box_src[1] * sc + py)),
        int(np.ceil(box_src[2] * sc + px)),
        int(np.ceil(box_src[3] * sc + py)),
    ]


def _load_clip_frames_15fps(video_path: Path, n_target_frames: int) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(video_path)
    frames: list[np.ndarray] = []
    while len(frames) < n_target_frames:
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise RuntimeError(f"Aucune frame lue dans {video_path}")
    while len(frames) < n_target_frames:
        frames.append(frames[-1].copy())
    return frames


def _build_hdf5_ref_for_window(
    cfg: dict[str, Any],
    win_start: float,
    win_end: float,
) -> dict[str, Any]:
    """Construit la trace de reference HDF5 a 1 Hz pour les segments reels (null sur segments injectes)."""
    chapters = cfg["chapters"]
    clips = cfg["source_sequence"]["clips"]
    clip_data: dict[str, tuple[np.ndarray, float, float, np.ndarray]] = {}
    for cl in clips:
        npz_p = ROOT / cl["cleaned_npz"]
        if npz_p.is_file():
            z = np.load(npz_p)
            sig = np.asarray(z["signal"], dtype=np.float64)
            fs = float(z["fs_hz"])
            t0 = float(z["t0"])
            sig_norm = (sig - float(np.mean(sig))) / max(float(np.std(sig)), 1e-6)
            peaks = t0 + detect_breath_peaks(sig, fs)
            clip_data[cl["id"]] = (sig_norm, fs, t0, peaks)

    trace: list[dict[str, Any]] = []
    n_sec = int(round(win_end - win_start))
    for rel_s in range(n_sec):
        abs_t = win_start + float(rel_s)
        ch = chapter_at_time(chapters, abs_t)
        if bool(ch.get("simule", False)):
            trace.append({"timestamp": float(rel_s), "waveform_norm": None, "ref_rate_bpm": None})
            continue
        # Trouver le clip correspondant
        found = None
        for cl in clips:
            c0 = float(cl["start_sec"])
            c1 = c0 + float(cl["duration_sec"])
            if c0 - 1e-6 <= abs_t < c1 - 1e-6:
                found = (cl["id"], abs_t - c0)
                break
        if found is None or found[0] not in clip_data:
            trace.append({"timestamp": float(rel_s), "waveform_norm": None, "ref_rate_bpm": None})
            continue
        cid, local_t = found
        sig_norm, fs, t0, peaks = clip_data[cid]
        idx = min(len(sig_norm) - 1, max(0, int(round((local_t - t0) * fs))))
        ref_bpm = None
        if local_t >= 29.0:
            wr = window_resp_rate_from_peaks(
                peaks, max(0.0, local_t + 1.0 - 30.0), local_t + 1.0,
                context_sec=30.0, max_pause_sec=6.0, bpm_range=(10.0, 90.0),
            )
            if np.isfinite(wr["rate_bpm"]) and wr["active_fraction"] >= 0.5:
                ref_bpm = round(float(wr["rate_bpm"]), 2)
        trace.append({
            "timestamp": float(rel_s),
            "waveform_norm": round(float(sig_norm[idx]), 4),
            "ref_rate_bpm": ref_bpm,
        })

    return {
        "sample_hz": 1.0,
        "note": "seuils de la respiration calibres sur toutes les donnees AIR (pas un test independant) ; null sur segments injectes",
        "trace_1hz": trace,
    }


def run_export(
    config_path: Path,
    out_dir: Path,
    preview: bool,
    no_blur: bool,
    device: str | None,
) -> dict[str, Any]:
    cfg, demo_cfg_sha = load_demo5min_config(config_path)
    cuts_all = [float(c) for c in cfg["cuts_sec"]]
    chapters_all = cfg["chapters"]
    overlap_errs = validate_no_injection_overlaps_cut(chapters_all, cuts_all)
    if overlap_errs:
        raise ValueError("Configuration invalide : " + " ; ".join(overlap_errs))

    fps = float(cfg["export_fps"])  # 15.0
    dst_w = int(cfg["export_width"])  # 1280
    dst_h = int(cfg["export_height"])  # 720
    overlay_step = max(1, int(round(fps / float(cfg["overlay_hz"]))))  # 3 frames = 5 Hz
    sec_step = max(1, int(round(fps)))  # 15 frames = 1 Hz
    resp_win_sec = float(cfg["resp_window_sec"])
    resp_stride_sec = float(cfg["resp_stride_sec"])

    if preview:
        win_start = float(cfg["preview_20s"]["start_sec"])
        win_end = float(cfg["preview_20s"]["end_sec"])
    else:
        win_start = 0.0
        win_end = float(cfg["total_duration_sec"])
    total_dur = win_end - win_start
    n_total_frames = int(round(total_dur * fps))

    # Charger uniquement les clips necessaires pour la fenetre [win_start, win_end)
    clips_cfg = cfg["source_sequence"]["clips"]
    clip_frames_map: dict[str, list[np.ndarray]] = {}
    for cl in clips_cfg:
        c0 = float(cl["start_sec"])
        c1 = c0 + float(cl["duration_sec"])
        if c1 <= win_start + 1e-6 or c0 >= win_end - 1e-6:
            continue
        clip_frames_map[cl["id"]] = _load_clip_frames_15fps(ROOT / cl["video"], int(round(cl["duration_sec"] * fps)))

    # Charger l'image SyRIP Prone si necessaire
    syrip_imgs: dict[str, np.ndarray] = {}
    for ch in chapters_all:
        if ch.get("kind") == "prone_syrip_image":
            p_img = ROOT / ch["image_path"]
            bgr = cv2.imread(str(p_img))
            if bgr is None:
                raise FileNotFoundError(p_img)
            syrip_imgs[ch["id"]] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    # Initialiser le pipeline v1 exactement livre (aucune modification)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    pipe = NannycareV1Pipeline(
        pose_variant="mobile",
        pose_flip_test=False,
        resp_backend="spectral_old_band",
        resp_roi_mode="central_50pct",
        device=device,
    )
    _, alerts_sha = load_alerts_v0_config(DEFAULT_ALERTS_CONFIG)
    _, resp_sha = load_respiration_v1_config(DEFAULT_RESPIRATION_CONFIG)

    rng = np.random.default_rng(int(cfg["seed"]))

    # Preparer chapitres et coupures recalibres en temps relatif [0, total_dur]
    cuts_rel: list[dict[str, Any]] = []
    for idx_c, c_abs in enumerate(cuts_all):
        if win_start + 1e-6 < c_abs < win_end - 1e-6:
            from_id = clips_cfg[idx_c]["id"] if idx_c < len(clips_cfg) else "prev"
            to_id = clips_cfg[idx_c + 1]["id"] if idx_c + 1 < len(clips_cfg) else "next"
            cuts_rel.append({
                "timestamp": round(c_abs - win_start, 3),
                "from_clip": from_id,
                "to_clip": to_id,
                "reason": "frontiere_clip_AIR_60s",
                "respiration_reset": True,
            })
    cut_rel_times = [float(c["timestamp"]) for c in cuts_rel]

    chapters_rel: list[dict[str, Any]] = []
    injected_raw: list[dict[str, Any]] = []
    for ch in chapters_all:
        s0 = max(win_start, float(ch["start_sec"]))
        s1 = min(win_end, float(ch["end_sec"]))
        if s1 - s0 <= 1e-6:
            continue
        ch_entry = {
            "id": str(ch["id"]),
            "label": str(ch["label"]),
            "start_sec": round(s0 - win_start, 3),
            "end_sec": round(s1 - win_start, 3),
            "simule": bool(ch.get("simule", False)),
            "kind": str(ch["kind"]),
            "description": str(ch.get("description", "")),
        }
        chapters_rel.append(ch_entry)
        if ch_entry["simule"]:
            injected_raw.append({
                "segment": ch_entry["id"],
                "cause": ch.get("cause"),
                "start_sec": ch_entry["start_sec"],
                "end_sec": ch_entry["end_sec"],
                "expected_levels": list(ch.get("expected_levels", [])),
            })

    def _raw_real_frame_at(abs_t: float) -> tuple[np.ndarray, str]:
        for cl in clips_cfg:
            c0 = float(cl["start_sec"])
            c1 = c0 + float(cl["duration_sec"])
            if c0 - 1e-6 <= abs_t < c1 - 1e-6:
                local_f = min(len(clip_frames_map[cl["id"]]) - 1, max(0, int(round((abs_t - c0) * fps))))
                return clip_frames_map[cl["id"]][local_f], cl["id"]
        last_cl = clips_cfg[-1]
        return clip_frames_map[last_cl["id"]][-1], last_cl["id"]

    # Boucle principale a 15 fps : inference 5 Hz (pose/visage) + 1 Hz (posture/respiration/record) + encodage floute
    out_frames: list[np.ndarray] = []
    blur_stats: list[dict[str, Any]] = []
    pose_5hz: list[dict[str, Any]] = []
    face_5hz: list[dict[str, Any]] = []
    records_1hz: list[dict[str, Any]] = []

    # Buffer 4 Hz pour respiration (reinitialise a chaque coupure AIR) et segments pour signal 4 Hz
    resp_eff_hz = fps / 4.0  # 1 frame sur 4 a 15 fps -> 3.75 Hz (~4 Hz) ; exact pour l'estimateur spectral
    resp_buf_len = max(16, int(round(resp_win_sec * resp_eff_hz)))
    resp_buf_frames: list[np.ndarray] = []
    motion_segments: list[tuple[list[np.ndarray], list[float]]] = [([], [])]
    sec_since_last_cut = 0
    last_resp_dict: dict[str, Any] | None = None

    # Etat floutage & patch & gel
    last_known_blur_box_dst: list[int] | None = None
    last_known_patch_head_box: list[float] | None = None
    frozen_ref_frame: np.ndarray | None = None
    prev_ch_id: str | None = None
    prev_clip_id: str | None = None
    latest_blur_box_src: list[int] | None = None

    # Latences mesurees sur machine de developpement
    lat_pose_ms: list[float] = []
    lat_posture_ms: list[float] = []
    lat_face_ms: list[float] = []
    lat_f2d_ms: list[float] = []
    lat_resp_ms: list[float] = []

    if hasattr(pipe.resp_estimator, "reset_state"):
        pipe.resp_estimator.reset_state()

    for f_i in range(n_total_frames):
        rel_t = f_i / fps
        abs_t = win_start + rel_t
        ch = chapter_at_time(chapters_all, abs_t)
        ch_id = str(ch["id"])
        ch_kind = str(ch["kind"])
        is_simule = bool(ch.get("simule", False))

        raw_real, clip_id = _raw_real_frame_at(abs_t)

        # Detecter coupure AIR -> reset respiration + reset derniere boite flou + nouveau segment signal 4 Hz
        is_cut_now = (prev_clip_id is not None and clip_id != prev_clip_id)
        if is_cut_now:
            resp_buf_frames.clear()
            if hasattr(pipe.resp_estimator, "reset_state"):
                pipe.resp_estimator.reset_state()
            sec_since_last_cut = 0
            last_resp_dict = None
            last_known_blur_box_dst = None
            last_known_patch_head_box = None
            motion_segments.append(([], []))
        prev_clip_id = clip_id

        # Detecter changement de chapitre (ex: passage reel <-> image SyRIP) -> reset boite flou / gel
        if prev_ch_id is not None and ch_id != prev_ch_id:
            if ch_kind == "prone_syrip_image" or (prev_ch_id in syrip_imgs):
                last_known_blur_box_dst = None
            if ch_kind == "frozen_frames":
                frozen_ref_frame = raw_real.copy()
            else:
                frozen_ref_frame = None
            if ch_kind != "covered_face_patch":
                last_known_patch_head_box = None
        prev_ch_id = ch_id

        # Construire la frame ORIGINALE de la scene (avant floutage)
        if ch_kind == "real":
            frame_orig = raw_real
        elif ch_kind == "covered_face_patch":
            # Determiner la boite tete de la pose sur la frame brute AVANT application du patch (toutes les 3 frames = 5 Hz)
            if f_i % overlay_step == 0 or last_known_patch_head_box is None:
                p_pre = pipe.pose_estimator.predict(raw_real, bbox_xywh=None)
                if p_pre["valid"]:
                    hb = estimate_face_box_from_pose(
                        p_pre["keypoints_xy"], p_pre["scores"], raw_real.shape[1], raw_real.shape[0]
                    )
                    if hb is not None:
                        last_known_patch_head_box = [float(v) for v in hb]
            frame_orig, _ = apply_pose_based_covered_face_patch(raw_real, last_known_patch_head_box, rng)
        elif ch_kind == "prone_syrip_image":
            base_s = syrip_imgs[ch_id]
            sigma = float(ch.get("noise_sigma", 2.0))
            frame_orig = np.clip(
                base_s.astype(np.float32) + rng.normal(0.0, sigma, size=base_s.shape).astype(np.float32),
                0, 255,
            ).astype(np.uint8)
        elif ch_kind == "frozen_frames":
            if frozen_ref_frame is None:
                frozen_ref_frame = raw_real.copy()
            frame_orig = frozen_ref_frame
        else:
            frame_orig = raw_real

        # Alimentation du buffer respiration (~4 Hz : 1 frame sur 4 a 15 fps)
        if f_i % 4 == 0:
            # Uniformiser la taille si le chapitre est une image SyRIP de taille differente
            fr_r = frame_orig
            if resp_buf_frames and fr_r.shape[:2] != resp_buf_frames[-1].shape[:2]:
                fr_r = cv2.resize(fr_r, (resp_buf_frames[-1].shape[1], resp_buf_frames[-1].shape[0]))
            resp_buf_frames.append(fr_r)
            if len(resp_buf_frames) > resp_buf_len:
                resp_buf_frames.pop(0)
            motion_segments[-1][0].append(fr_r)
            motion_segments[-1][1].append(rel_t)

        # Inference 5 Hz (pose + visage) sur la frame ORIGINALE non floutee
        if f_i % overlay_step == 0:
            h_o, w_o = frame_orig.shape[:2]
            t_p0 = time.perf_counter()
            pose_out = pipe.pose_estimator.predict(frame_orig, bbox_xywh=None)
            dt_pose = (time.perf_counter() - t_p0) * 1000.0
            lat_pose_ms.append(dt_pose)

            t_f0 = time.perf_counter()
            if pose_out["valid"]:
                fbox = estimate_face_box_from_pose(pose_out["keypoints_xy"], pose_out["scores"], w_o, h_o)
                face_raw = pipe.face_estimator.predict(frame_orig, bbox_xywh=fbox) if fbox is not None else None
            else:
                face_raw = None
            dt_face = (time.perf_counter() - t_f0) * 1000.0
            lat_face_ms.append(dt_face)

            pose_valid = bool(pose_out["valid"])
            face_valid = bool(face_raw is not None and face_raw["valid"])
            face_couvert = bool(face_raw["couvert"]) if face_raw is not None else False
            pose_kpts_norm = normalize_pose_keypoints(
                pose_out["keypoints_xy"], pose_out["scores"], w_o, h_o, dst_w, dst_h, valid=pose_valid
            )
            face_pts_norm = normalize_face_landmarks(
                face_raw["reperes_68"] if face_raw is not None else np.zeros((68, 2)),
                w_o, h_o, dst_w, dst_h, valid=face_valid,
            )
            mouth_exp, eye_exp = compute_experimental_face_ratios(
                face_raw["reperes_68"] if face_raw is not None else None, face_valid
            )

            pose_5hz.append({
                "timestamp": round(rel_t, 3),
                "valid": pose_valid,
                "confidence": round(float(pose_out["confidence"]), 4),
                "keypoints_17": pose_kpts_norm,
            })
            face_5hz.append({
                "timestamp": round(rel_t, 3),
                "valid": face_valid,
                "couvert": face_couvert,
                "reperes_68": face_pts_norm,
                "mouth_open_ratio_exp": mouth_exp,
                "eye_open_ratio_exp": eye_exp,
            })

            latest_blur_box_src = compute_face_blur_box(
                w_o, h_o,
                face_pts_68=face_raw["reperes_68"] if face_raw is not None else None,
                face_valid=face_valid,
                pose_kpts_17=pose_out["keypoints_xy"],
                pose_scores_17=pose_out["scores"],
                pose_valid=pose_valid,
            )

            # Record 1 Hz (posture + visage couvert + respiration)
            if f_i % sec_step == 0:
                t_c0 = time.perf_counter()
                if pose_valid:
                    posture_raw = pipe.posture_classifier.predict(pose_out["keypoints_xy"], pose_out["scores"])
                else:
                    posture_raw = {
                        "classe": "inconnue",
                        "classe_checkpoint": None,
                        "probabilites": {c: 0.0 for c in ("Supine", "Prone", "Sitting", "Standing")},
                        "confiance": 0.0,
                        "valid": False,
                    }
                dt_post = (time.perf_counter() - t_c0) * 1000.0
                lat_posture_ms.append(dt_post)
                lat_f2d_ms.append(dt_pose + dt_post + dt_face)

                # Respiration : fenetre 30 s toutes les 5 s, remise a zero a chaque coupure
                if ch_kind == "prone_syrip_image":
                    resp_dict = {
                        "rate_bpm": None,
                        "confidence": 0.0,
                        "valid": False,
                        "fallback_used": True,
                        "status": "indisponible",
                        "reason": "images fixes",
                    }
                elif sec_since_last_cut < int(resp_win_sec):
                    resp_dict = {
                        "rate_bpm": None,
                        "confidence": 0.0,
                        "valid": False,
                        "fallback_used": True,
                        "status": "en_attente",
                        "reason": "en attente (30 s d'historique requis)",
                    }
                else:
                    if (sec_since_last_cut - int(resp_win_sec)) % int(resp_stride_sec) == 0 and len(resp_buf_frames) >= resp_buf_len:
                        t_r0 = time.perf_counter()
                        rr = pipe.resp_estimator.estimate_window(
                            np.stack(resp_buf_frames[-resp_buf_len:], axis=0),
                            fps=resp_eff_hz,
                            roi_box_xywh=None,
                        )
                        lat_resp_ms.append((time.perf_counter() - t_r0) * 1000.0)
                        last_resp_dict = {
                            "rate_bpm": round(float(rr["rate_bpm"]), 2) if rr["rate_bpm"] is not None else None,
                            "confidence": round(float(rr["confidence"]), 4),
                            "valid": bool(rr["valid"]),
                            "fallback_used": bool(rr["fallback_used"]),
                            "status": "valide" if rr["valid"] else "non_fiable",
                            "reason": None if rr["valid"] else "confiance_ou_mouvement_hors_seuil",
                        }
                    resp_dict = dict(last_resp_dict) if last_resp_dict is not None else {
                        "rate_bpm": None,
                        "confidence": 0.0,
                        "valid": False,
                        "fallback_used": True,
                        "status": "en_attente",
                        "reason": "en attente (30 s d'historique requis)",
                    }

                face_scores = (
                    [round(float(s), 4) for s in face_raw["scores_reperes"]]
                    if face_raw is not None
                    else [0.0] * 68
                )
                records_1hz.append({
                    "timestamp": round(rel_t, 3),
                    "simule": is_simule,
                    "segment": ch_id,
                    "chapter_id": ch_id,
                    "pose_valid": pose_valid,
                    "pose": {
                        "valid": pose_valid,
                        "confidence": round(float(pose_out["confidence"]), 4),
                        "keypoints_17": pose_kpts_norm,
                    },
                    "posture": {
                        "classe": str(posture_raw["classe"]),
                        "classe_checkpoint": posture_raw["classe_checkpoint"],
                        "probabilites": {k: round(float(v), 4) for k, v in posture_raw["probabilites"].items()},
                        "confiance": round(float(posture_raw["confiance"]), 4),
                        "valid": bool(posture_raw["valid"]),
                    },
                    "visage": {
                        "reperes_68": face_pts_norm,
                        "score_par_repere": face_scores,
                        "couvert": face_couvert,
                        "confiance": round(float(face_raw["confiance"]), 4) if face_raw is not None else 0.0,
                        "valid": face_valid,
                        "mouth_open_ratio_exp": mouth_exp,
                        "eye_open_ratio_exp": eye_exp,
                    },
                    "respiration": resp_dict,
                })
                sec_since_last_cut += 1

        # Encodage video 1280x720 : letterbox + floutage obligatoire par defaut + filigrane SIMULE / marqueur coupure
        canvas, lb = letterbox_frame_rgb(frame_orig, dst_w, dst_h)
        if not no_blur:
            raw_box_dst = _map_box_to_letterbox(latest_blur_box_src, lb)
            box_dst, box_src_kind = resolve_blur_box_with_fallback(
                raw_box_dst, last_known_blur_box_dst, dst_w, dst_h
            )
            if box_src_kind == "detected":
                last_known_blur_box_dst = list(box_dst)
            canvas, bstat = apply_face_blur_and_measure(canvas, box_dst)
            if bstat is not None:
                bstat["box_source"] = box_src_kind
                blur_stats.append(bstat)

        is_cut_banner = any(0.0 <= (rel_t - ct) < 1.0 for ct in cut_rel_times)
        canvas = draw_watermark_and_cut_marker(canvas, is_simule=is_simule, is_cut_banner=is_cut_banner)
        out_frames.append(canvas)

    # Extraire le signal de mouvement filtre 4 Hz par segment sans coupure
    motion_signal_4hz: list[dict[str, Any]] = []
    for seg_frames, seg_ts in motion_segments:
        if not seg_frames:
            continue
        motion_signal_4hz.extend(
            extract_filtered_motion_4hz_segment(seg_frames, seg_ts, fs=resp_eff_hz, band_hz=(0.25, 0.75), roi_frac=0.5)
        )

    # Alertes v0 exactes sur records 1 Hz + annotation liens/delais
    t_a0 = time.perf_counter()
    raw_events = evaluate_alerts(records_1hz, config_path=DEFAULT_ALERTS_CONFIG)
    dt_alerts_ms = (time.perf_counter() - t_a0) * 1000.0
    events_annotated, injected_summary = annotate_demo5min_events(raw_events, injected_raw)

    # Ecriture video & journal
    out_dir.mkdir(parents=True, exist_ok=True)
    if preview:
        vid_name = "demo_preview_20s_NON_FLOUTE.mp4" if no_blur else "demo_preview_20s.mp4"
        j_name = "journal_preview_20s.json"
    else:
        vid_name = "demo_5min_NON_FLOUTE.mp4" if no_blur else "demo_5min.mp4"
        j_name = "journal.json"
    video_path = out_dir / vid_name
    journal_path = out_dir / j_name

    write_h264_mp4(out_frames, video_path, fps=fps)
    blur_check_meta = summarize_blur_measurements(None if no_blur else blur_stats)

    latency_meta = {
        "note": "machine de developpement, non mesure sur cible embarquee",
        "device": str(pipe.device),
        "pose_mean_ms": round(float(np.mean(lat_pose_ms)), 2) if lat_pose_ms else 0.0,
        "pose_p95_ms": round(float(np.percentile(lat_pose_ms, 95)), 2) if lat_pose_ms else 0.0,
        "posture_mean_ms": round(float(np.mean(lat_posture_ms)), 2) if lat_posture_ms else 0.0,
        "face_mean_ms": round(float(np.mean(lat_face_ms)), 2) if lat_face_ms else 0.0,
        "face_p95_ms": round(float(np.percentile(lat_face_ms, 95)), 2) if lat_face_ms else 0.0,
        "frame_to_decision_mean_ms": round(float(np.mean(lat_f2d_ms)), 2) if lat_f2d_ms else 0.0,
        "frame_to_decision_p95_ms": round(float(np.percentile(lat_f2d_ms, 95)), 2) if lat_f2d_ms else 0.0,
        "respiration_window_mean_ms": round(float(np.mean(lat_resp_ms)), 2) if lat_resp_ms else None,
        "alerts_v0_total_ms": round(float(dt_alerts_ms), 3),
    }

    journal = {
        "meta": {
            "scenario_id": "demo_5min_preview_20s" if preview else "demo_5min_nannycare",
            "scenario_title": "NANNYCARE — Démonstration 5 minutes (AIR-125/S01 RGB + injections étiquetées)",
            "selection_note": (
                "séquence choisie parce que les modèles y produisent des sorties exploitables, non représentative ; "
                "seuils de la respiration calibrés sur toutes les données AIR (pas un test indépendant) ; "
                "pose et visage n'ont pas été entraînés sur AIR"
            ),
            "render_mode": "simulation : relecture d'un fichier (rendu hors ligne)",
            "interpolation_note": "pose_5hz et face_5hz echantillonnes a 5 Hz ; l'interface interpole lineairement entre deux echantillons pour un affichage fluide.",
            "duration_sec": round(total_dur, 3),
            "fps": fps,
            "resolution": [dst_w, dst_h],
            "video_filename": vid_name,
            "blurred_video": not no_blur,
            "blur_check": blur_check_meta,
            "preview_only": preview,
            "preview_window_sec": [win_start, win_end] if preview else None,
            "demo_config_sha256": demo_cfg_sha,
            "alerts_config_sha256": alerts_sha,
            "respiration_config_sha256": resp_sha,
            "latency": latency_meta,
            "limits_notice": [
                "Prototype académique, pas un dispositif médical, aucune interprétation clinique.",
                "Séquence choisie parce que les modèles y produisent des sorties exploitables, non représentative.",
                "Respiration : signal secondaire, méthode classique non apprise, 30 s d'historique requis, ne déclenche pas d'alerte seul ; seuils calibrés sur toutes les données AIR (pas un test indépendant).",
                "Visage couvert (injection) : résultat circulaire avec la calibration de la règle ; non validé sur données réelles.",
                "Classe « côté » non disponible ; aucun modèle d'expressions faciales (indicateurs bouche/yeux expérimentaux non validés sur nourrissons).",
                "Aucun composant AGPL dans la chaîne par défaut ; demande de brevet US 2024/0193809 à porter à la connaissance de l'encadrant.",
            ],
        },
        "chapters": chapters_rel,
        "cuts": cuts_rel,
        "records": records_1hz,
        "pose_5hz": pose_5hz,
        "face_5hz": face_5hz,
        "motion_signal_4hz": motion_signal_4hz,
        "respiration_reference": _build_hdf5_ref_for_window(cfg, win_start, win_end),
        "events": events_annotated,
        "injected_events": injected_summary,
    }
    journal_path.write_text(json.dumps(journal, indent=2, ensure_ascii=False), encoding="utf-8")

    check = verify_demo5min_outputs(
        video_path=video_path,
        journal_path=journal_path,
        expected_duration_sec=total_dur,
        expected_w=dst_w,
        expected_h=dst_h,
        expected_fps=fps,
        blur_measurements=None if no_blur else blur_stats,
    )
    check["latency_dev_machine_ms"] = latency_meta
    check["injected_events"] = injected_summary
    check["events_preview"] = [
        {
            "timestamp": e["timestamp"],
            "niveau": e["niveau"],
            "causes": e["causes"],
            "delai_depuis_injection_sec": e["delai_depuis_injection_sec"],
            "non_injectee": e["non_injectee"],
        }
        for e in events_annotated
    ]
    return check


def main() -> None:
    ap = argparse.ArgumentParser(description="Exporte la demonstration 5 minutes (ou apercu 20 s avec --preview).")
    ap.add_argument("--config", type=str, default=str(DEFAULT_DEMO5MIN_CONFIG))
    ap.add_argument("--out-dir", type=str, default=None)
    ap.add_argument("--preview", action="store_true", help="Exporter uniquement l'extrait 20 s (porte Phase 4).")
    ap.add_argument("--no-blur", action="store_true", help="Produire *_NON_FLOUTE.mp4 (desactive par defaut).")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = ap.parse_args()

    out_dir = Path(args.out_dir) if args.out_dir else (ROOT / ("data/demo_5min/preview_20s" if args.preview else "data/demo_5min"))
    dev = None if args.device == "auto" else args.device

    check = run_export(
        config_path=Path(args.config),
        out_dir=out_dir,
        preview=args.preview,
        no_blur=args.no_blur,
        device=dev,
    )
    print(json.dumps(check, indent=2, ensure_ascii=False))
    if not check["ok"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
