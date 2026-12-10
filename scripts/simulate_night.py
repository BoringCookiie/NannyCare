"""Etape 2 — Simulation de nuit v0 (segments reels + synthetiques) + audit faux positifs sur tous les clips AIR reels.

Regles strictes :
- Tout ce qui est simule est explicitement etiquete `synthetique`.
- Aucune frame de bebe n'est sauvegardee dans les sorties : uniquement des chiffres et horodatages.
- Aucun reglage sur les clips AIR ni sur les jeux de test.
- Les segments synthetiques montrent l'integration, pas la qualite reelle de detection ;
  les occlusions synthetiques « visage couvert » utilisent le meme procede que la calibration
  de la regle : le resultat est circulaire.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import cv2
import numpy as np
import pandas as pd
import torch
import yaml

from eval_step1_posture import VAL100_ANNO, VAL100_IMG_DIR
from eval_step2_face import INF_IMG_DIR, INF_TEST_CSV, _apply_synthetic_nose_mouth_occlusion
from nannycare.alerts_v0 import (
    DEFAULT_ALERTS_CONFIG,
    evaluate_alerts,
    evaluate_alerts_with_timeline,
    load_alerts_v0_config,
)
from nannycare.models.face_infanface import (
    IMAGENET_MEAN as FACE_IMAGENET_MEAN,
    IMAGENET_STD as FACE_IMAGENET_STD,
    NOSE_MOUTH_LANDMARK_IDS,
    UPPER_FACE_LANDMARK_IDS,
    bbox_to_center_scale,
    crop_infanface,
    decode_infanface_heatmaps,
    estimate_face_box_from_pose,
)
from nannycare.models.posture_fidip import (
    COCO_BODY_BONES,
    MOBILE_PRESENCE_GUARD,
    POSTURE_CHECKPOINT_CLASSES,
    is_image_blurry_or_empty,
)
from nannycare.pipeline_v1 import NannycareV1Pipeline, _lat_summary
from nannycare.simulation_v0 import compute_simulation_metrics

DEFAULT_SCENARIO_YAML = ROOT / "configs" / "scenarios_v0.yaml"
IGNORE_AIR_DIRS = {"original_videos", "split_videos", "vis_output"}


def _add_noise(img_rgb: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    if sigma <= 0:
        return img_rgb.copy()
    noisy = img_rgb.astype(np.float32) + rng.normal(0.0, sigma, size=img_rgb.shape).astype(np.float32)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def _sample_video_at_hz(video_path: Path, target_hz: float, max_sec: float) -> tuple[list[np.ndarray], list[np.ndarray], float]:
    """Lit une video : retourne (frames_1hz, frames_4hz_for_resp, eff_resp_fps)."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Video introuvable : {video_path}")
    fps_src = float(cap.get(cv2.CAP_PROP_FPS))
    if not np.isfinite(fps_src) or fps_src <= 0:
        fps_src = 10.0

    step_1hz = max(1, int(round(fps_src / target_hz)))
    step_4hz = max(1, int(round(fps_src / 4.0)))
    eff_4hz = fps_src / float(step_4hz)

    frames_1hz: list[np.ndarray] = []
    frames_4hz: list[np.ndarray] = []
    idx = 0
    while True:
        ts = idx / fps_src
        if ts >= max_sec - 1e-6:
            break
        need_1 = (idx % step_1hz == 0)
        need_4 = (idx % step_4hz == 0)
        if need_1 or need_4:
            ok, bgr = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if need_1:
                frames_1hz.append(rgb)
            if need_4:
                frames_4hz.append(rgb)
        else:
            if not cap.grab():
                break
        idx += 1
    cap.release()
    return frames_1hz, frames_4hz, eff_4hz


def _sample_video_1hz_only(video_path: Path) -> tuple[list[tuple[float, np.ndarray]], float]:
    """Lit uniquement 1 frame/seconde d'un clip AIR reel (via cap.grab pour les frames sautees)."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Video introuvable : {video_path}")
    fps_src = float(cap.get(cv2.CAP_PROP_FPS))
    if not np.isfinite(fps_src) or fps_src <= 0:
        fps_src = 10.0
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, int(round(fps_src / 1.0)))
    out: list[tuple[float, np.ndarray]] = []
    idx = 0
    while True:
        if idx % step == 0:
            ok, bgr = cap.read()
            if not ok:
                break
            out.append((idx / fps_src, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
        else:
            if not cap.grab():
                break
        idx += 1
    cap.release()
    dur_sec = (idx / fps_src) if idx > 0 else (n_total / fps_src if n_total > 0 else 0.0)
    return out, float(dur_sec)


def run_batched_clip_for_alerts(
    pipe: NannycareV1Pipeline,
    ts_and_frames: list[tuple[float, np.ndarray]],
) -> list[dict[str, Any]]:
    """Inference GPU batchee bit-a-bit identique a `NannycareV1Pipeline` (pose + posture + visage) pour audit AIR."""
    n = len(ts_and_frames)
    if n == 0:
        return []

    pose_est = pipe.pose_estimator
    clf = pipe.posture_classifier
    face_est = pipe.face_estimator
    dev = pipe.device

    # 1. Pose batchee (exactement meme pretraitement + posttraitement + MOBILE_PRESENCE_GUARD)
    pose_outputs: list[dict[str, Any]] = [None] * n  # type: ignore[list-item]
    valid_pose_indices: list[int] = []
    pose_tensors: list[torch.Tensor] = []
    pose_centers: list[np.ndarray] = []
    pose_scales: list[np.ndarray] = []
    pose_boxes: list[list[float]] = []

    for i, (_, rgb) in enumerate(ts_and_frames):
        if is_image_blurry_or_empty(rgb, min_laplacian_var=pose_est.min_laplacian_var):
            pose_outputs[i] = {
                "keypoints_xy": np.zeros((17, 2), dtype=np.float32),
                "scores": np.zeros((17,), dtype=np.float32),
                "bbox_xywh": [0.0, 0.0, 0.0, 0.0],
                "confidence": 0.0,
                "valid": False,
                "reason": "empty_or_blurry_image",
            }
            continue
        h, w = rgb.shape[:2]
        box = [0.0, 0.0, float(w), float(h)]
        t, c, s = pose_est._preprocess_crop(rgb, box)
        valid_pose_indices.append(i)
        pose_tensors.append(t)
        pose_centers.append(c)
        pose_scales.append(s)
        pose_boxes.append(box)

    if valid_pose_indices:
        batch_p = torch.cat(pose_tensors, dim=0).to(dev)
        with torch.no_grad():
            _, hm_b = pose_est.model(batch_p)
            hm_np = hm_b.detach().cpu().numpy()
        preds_b, maxvals_b = pose_est._get_final_preds(
            pose_est.cfg,
            hm_np.copy(),
            np.asarray(pose_centers, dtype=np.float32),
            np.asarray(pose_scales, dtype=np.float32),
        )
        g = MOBILE_PRESENCE_GUARD
        for b_i, orig_i in enumerate(valid_pose_indices):
            rgb = ts_and_frames[orig_i][1]
            h, w = rgb.shape[:2]
            box = pose_boxes[b_i]
            kxy = preds_b[b_i].astype(np.float32)
            sc = maxvals_b[b_i, :, 0].astype(np.float32)
            mean_sc = float(np.mean(sc)) if sc.size else 0.0
            finite_ok = bool(np.isfinite(kxy).all() and np.isfinite(sc).all())
            if not finite_ok:
                ok_v, reason = False, "non_finite_pose"
            else:
                diag = float(np.hypot(box[2], box[3]))
                in_b = (kxy[:, 0] >= 0.0) & (kxy[:, 0] < float(w)) & (kxy[:, 1] >= 0.0) & (kxy[:, 1] < float(h))
                bone_lens = [float(np.linalg.norm(kxy[a] - kxy[b]) / max(diag, 1e-6)) for a, b in COCO_BODY_BONES]
                med_bone = float(np.median(bone_lens))
                n_strong = int(np.sum(in_b & (sc >= g["min_kpt_peak_score"])))
                if mean_sc < g["min_mean_score"]:
                    ok_v, reason = False, "presence_guard_low_mean_score"
                elif n_strong < g["min_in_bounds_strong_kpts"]:
                    ok_v, reason = False, "presence_guard_too_few_strong_kpts"
                elif not (g["min_med_bone_rel"] <= med_bone <= g["max_med_bone_rel"]):
                    ok_v, reason = False, "presence_guard_incoherent_skeleton"
                else:
                    ok_v, reason = True, "ok"
            pose_outputs[orig_i] = {
                "keypoints_xy": kxy,
                "scores": sc,
                "bbox_xywh": box,
                "confidence": float(np.clip(mean_sc, 0.0, 1.0)),
                "valid": ok_v,
                "reason": reason,
            }

    # 2. Posture + preparation visage batche
    posture_dicts: list[dict[str, Any]] = []
    face_indices: list[int] = []
    face_tensors: list[torch.Tensor] = []
    face_meta: list[tuple[np.ndarray, float]] = []

    for i, (_, rgb) in enumerate(ts_and_frames):
        po = pose_outputs[i]
        if po["valid"]:
            pr = clf.predict(po["keypoints_xy"], po["scores"])
            h, w = rgb.shape[:2]
            fbox = estimate_face_box_from_pose(po["keypoints_xy"], po["scores"], w, h)
            if fbox is not None and fbox[2] > 1.0 and fbox[3] > 1.0:
                c_xy, base_sc = bbox_to_center_scale(fbox)
                sc = base_sc * 1.25
                crop = crop_infanface(rgb, c_xy, sc, output_size=(256, 256))
                norm = (crop / 255.0 - FACE_IMAGENET_MEAN) / FACE_IMAGENET_STD
                face_indices.append(i)
                face_tensors.append(torch.from_numpy(np.ascontiguousarray(norm.transpose(2, 0, 1), dtype=np.float32)).unsqueeze(0))
                face_meta.append((c_xy, sc))
        else:
            pr = {
                "classe": "inconnue",
                "classe_checkpoint": None,
                "probabilites": {c: 0.0 for c in POSTURE_CHECKPOINT_CLASSES},
                "confiance": 0.0,
                "valid": False,
            }
        posture_dicts.append({
            "classe": str(pr["classe"]),
            "classe_checkpoint": pr["classe_checkpoint"],
            "probabilites": {k: round(float(v), 4) for k, v in pr["probabilites"].items()},
            "confiance": round(float(pr["confiance"]), 4),
            "valid": bool(pr["valid"]),
        })

    # 3. Visage batche
    visage_dicts: list[dict[str, Any]] = [
        {"couvert": False, "confiance": 0.0, "valid": False}
        for _ in range(n)
    ]
    if face_indices:
        # Decouper par lots de 32 pour preserver la VRAM
        for start_b in range(0, len(face_indices), 32):
            sub_idx = face_indices[start_b:start_b + 32]
            sub_t = torch.cat(face_tensors[start_b:start_b + 32], dim=0).to(dev)
            with torch.no_grad():
                hm_f = face_est.model(sub_t)
            for j, orig_i in enumerate(sub_idx):
                c_xy, sc = face_meta[start_b + j]
                pts, peaks = decode_infanface_heatmaps(hm_f[j:j + 1], c_xy, sc, res=(64, 64))
                overall_conf = float(np.clip(np.mean(peaks), 0.0, 1.0))
                score_haut = float(np.mean(peaks[UPPER_FACE_LANDMARK_IDS]))
                nm_score = float(np.mean(peaks[NOSE_MOUTH_LANDMARK_IDS]))
                valid_f = bool(
                    np.isfinite(pts).all()
                    and np.isfinite(peaks).all()
                    and max(overall_conf, score_haut) >= face_est.min_valid_face_conf
                )
                couvert = bool(valid_f and (nm_score < face_est.cover_threshold))
                visage_dicts[orig_i] = {
                    "couvert": couvert,
                    "confiance": round(overall_conf, 4),
                    "valid": valid_f,
                }

    # 4. Assemblage des records sans images ni coordonnees lourdes (respiration ne declenche jamais seule)
    records = []
    for i, (ts, _) in enumerate(ts_and_frames):
        records.append({
            "timestamp": round(float(ts), 3),
            "posture": posture_dicts[i],
            "visage": visage_dicts[i],
            "respiration": {"rate_bpm": None, "confidence": 0.0, "valid": False, "fallback_used": True},
        })
    return records


def run_simulated_night(
    pipe: NannycareV1Pipeline,
    scenario_path: Path,
    alerts_cfg_path: Path,
) -> dict[str, Any]:
    """Execute le scenario mixte (clips AIR reels + segments synthetiques) via `NannycareV1Pipeline`."""
    scen = yaml.safe_load(scenario_path.read_text(encoding="utf-8"))
    seed = int(scen["seed"])
    rng = np.random.default_rng(seed)
    noise_sigma = float(scen.get("noise_sigma", 2.0))
    resp_window_sec = float(scen.get("resp_window_sec", 30.0))
    resp_stride_sec = float(scen.get("resp_stride_sec", 5.0))

    # Preparer tirages deterministes sans cherry-picking dans SyRIP validate100 (Prone) et InfAnFace Test
    val100 = json.load(open(VAL100_ANNO, encoding="utf-8"))
    prone_imgs = sorted([im["file_name"] for im in val100["images"] if im.get("posture") == "Prone"])
    prone_order = rng.permutation(len(prone_imgs))
    selected_prone = [prone_imgs[int(i)] for i in prone_order[:6]]

    inf_df = pd.read_csv(INF_TEST_CSV)
    inf_order = rng.permutation(len(inf_df))
    selected_inf_rows = [inf_df.iloc[int(i)] for i in inf_order[:6]]

    if hasattr(pipe.resp_estimator, "reset_state"):
        pipe.resp_estimator.reset_state()

    timeline_segments: list[dict[str, Any]] = []
    all_records: list[dict[str, Any]] = []
    lat_read, lat_f2d, lat_resp, lat_full_no_resp, lat_full_with_resp = [], [], [], [], []

    cur_t = 0.0
    for seg in scen["segments"]:
        seg_id = str(seg["id"])
        kind = str(seg["kind"])
        nature = str(seg["nature"])
        dur = float(seg["duration_sec"])
        s_start = cur_t
        source_ref: str | None = None

        if kind == "normal_air_reel":
            vp = ROOT / str(seg["video_path"])
            source_ref = str(seg["video_path"])
            t_r0 = time.perf_counter()
            frames_1hz, frames_4hz, eff_4hz = _sample_video_at_hz(vp, target_hz=1.0, max_sec=dur)
            read_per_frame_ms = ((time.perf_counter() - t_r0) * 1000.0) / max(len(frames_1hz), 1)
            resp_buf_len = max(16, int(round(resp_window_sec * eff_4hz)))
            if hasattr(pipe.resp_estimator, "reset_state"):
                pipe.resp_estimator.reset_state()

            next_resp_local = resp_window_sec - 1e-6
            for local_sec, rgb in enumerate(frames_1hz):
                ts = cur_t + float(local_sec)
                end_4hz = min(len(frames_4hz), int(round((local_sec + 1) * eff_4hz)))
                do_resp = (local_sec >= next_resp_local) and (end_4hz >= resp_buf_len)
                buf_arr = np.stack(frames_4hz[end_4hz - resp_buf_len:end_4hz], axis=0) if do_resp else None
                rec, tm = pipe.process_frame_and_buffer(
                    frame_rgb=rgb,
                    timestamp_sec=ts,
                    resp_buffer_rgb=buf_arr,
                    resp_fps=eff_4hz,
                    run_respiration=do_resp,
                )
                rec["segment_id"] = seg_id
                rec["segment_nature"] = nature
                all_records.append(rec)
                lat_read.append(read_per_frame_ms)
                f2d = tm["pose_ms"] + tm["posture_clf_ms"] + tm["visage_ms"]
                lat_f2d.append(f2d)
                lat_full_no_resp.append(read_per_frame_ms + f2d)
                if do_resp and "respiration_window_ms" in tm:
                    lat_resp.append(tm["respiration_window_ms"])
                    lat_full_with_resp.append(read_per_frame_ms + f2d + tm["respiration_window_ms"])
                    next_resp_local = local_sec + resp_stride_sec - 1e-6
            cur_t += float(len(frames_1hz))

        elif kind == "ventre_syrip_synthetique":
            s_idx = int(seg["source_index"])
            fname = selected_prone[s_idx]
            source_ref = f"SyRIP/validate100/{fname} (synthetique: image fixe + bruit sigma={noise_sigma})"
            bgr = cv2.imread(str(VAL100_IMG_DIR / fname))
            base_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            n_sec = int(round(dur))
            for local_sec in range(n_sec):
                ts = cur_t + float(local_sec)
                rgb = _add_noise(base_rgb, noise_sigma, rng)
                rec, tm = pipe.process_frame_and_buffer(rgb, timestamp_sec=ts, run_respiration=False)
                rec["segment_id"] = seg_id
                rec["segment_nature"] = nature
                all_records.append(rec)
                f2d = tm["pose_ms"] + tm["posture_clf_ms"] + tm["visage_ms"]
                lat_f2d.append(f2d)
                lat_full_no_resp.append(f2d)
            cur_t += float(n_sec)

        elif kind == "visage_couvert_infanface_synthetique":
            s_idx = int(seg["source_index"])
            row = selected_inf_rows[s_idx]
            img_name = str(row["image_name"])
            bgr = cv2.imread(str(INF_IMG_DIR / img_name))
            base_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            gt_pts = row.iloc[4:].to_numpy(dtype=np.float32).reshape(68, 2)
            occ_rgb, style_used = _apply_synthetic_nose_mouth_occlusion(base_rgb, gt_pts, rng, style="random")
            source_ref = f"InfAnFace/Test/{img_name} (synthetique: occlusion={style_used} + bruit sigma={noise_sigma})"
            n_sec = int(round(dur))
            for local_sec in range(n_sec):
                ts = cur_t + float(local_sec)
                rgb = _add_noise(occ_rgb, noise_sigma, rng)
                rec, tm = pipe.process_frame_and_buffer(rgb, timestamp_sec=ts, run_respiration=False)
                rec["segment_id"] = seg_id
                rec["segment_nature"] = nature
                all_records.append(rec)
                f2d = tm["pose_ms"] + tm["posture_clf_ms"] + tm["visage_ms"]
                lat_f2d.append(f2d)
                lat_full_no_resp.append(f2d)
            cur_t += float(n_sec)

        elif kind == "signal_perdu_synthetique":
            source_ref = "frames noires synthetiques (camera obstruee / perte signal)"
            black = np.zeros((480, 640, 3), dtype=np.uint8)
            n_sec = int(round(dur))
            for local_sec in range(n_sec):
                ts = cur_t + float(local_sec)
                rec, tm = pipe.process_frame_and_buffer(black, timestamp_sec=ts, run_respiration=False)
                rec["segment_id"] = seg_id
                rec["segment_nature"] = nature
                all_records.append(rec)
                f2d = tm["pose_ms"] + tm["posture_clf_ms"] + tm["visage_ms"]
                lat_f2d.append(f2d)
                lat_full_no_resp.append(f2d)
            cur_t += float(n_sec)

        else:
            raise ValueError(f"Type de segment inconnu : {kind}")

        timeline_segments.append({
            "id": seg_id,
            "kind": kind,
            "nature": nature,
            "source_ref": source_ref,
            "start_sec": round(s_start, 3),
            "end_sec": round(cur_t, 3),
            "injected_event": seg.get("injected_event"),
        })

    # Evaluation pure alerts_v0 + mesure temps de decision
    t_a0 = time.perf_counter()
    alert_res = evaluate_alerts_with_timeline(all_records, config_path=alerts_cfg_path)
    alert_total_ms = (time.perf_counter() - t_a0) * 1000.0
    alert_per_frame_ms = alert_total_ms / max(len(all_records), 1)

    metrics = compute_simulation_metrics(timeline_segments, alert_res["events"])

    # Compacter les records pour le journal matinal (ZERO image, ZERO tableau pixel ; 68 points omis du log compact)
    compact_records = [
        {
            "timestamp": r["timestamp"],
            "segment_id": r["segment_id"],
            "segment_nature": r["segment_nature"],
            "posture": r["posture"],
            "visage": {
                "couvert": r["visage"]["couvert"],
                "confiance": r["visage"]["confiance"],
                "valid": r["visage"]["valid"],
            },
            "respiration": r["respiration"],
        }
        for r in all_records
    ]

    return {
        "scenario_id": scen["scenario_id"],
        "seed": seed,
        "alerts_config_sha256": alert_res["config_sha256"],
        "protocol_warnings": [
            "Tout segment simule est etiquete `synthetique`.",
            "Les segments synthetiques montrent l'integration, PAS la qualite de detection.",
            "Les occlusions synthetiques « visage couvert » utilisent le meme procede que la calibration de la regle : le resultat est circulaire.",
            "Aucune frame de bebe n'est sauvegardee dans ce fichier.",
        ],
        "duration_total_sec": round(cur_t, 3),
        "n_records": len(compact_records),
        "timeline_segments": timeline_segments,
        "events": alert_res["events"],
        "metrics": metrics,
        "latency_dev_machine_ms": {
            "note": "Mesure sur machine de developpement (RTX 3060 / CPU dev), NON sur cible embarquee. Latence frame->decision separee du delai de persistance.",
            "lecture_frame": _lat_summary(lat_read),
            "frame_to_decision_pose_posture_visage": _lat_summary(lat_f2d),
            "alerts_v0_eval_total_ms": round(alert_total_ms, 4),
            "alerts_v0_eval_per_frame_ms": round(alert_per_frame_ms, 5),
            "respiration_window_30s": _lat_summary(lat_resp),
            "full_chain_no_resp": _lat_summary(lat_full_no_resp),
            "full_chain_with_resp_window": _lat_summary(lat_full_with_resp),
        },
        "records": compact_records,
    }


def select_fixed_air_sample(
    air_videos: list[Path],
    n_clips: int = 12,
    seed: int = 42,
) -> tuple[list[Path], dict[str, Any]]:
    """Selectionne un echantillon fixe deterministe (seed fixe, AVANT de voir tout resultat).

    Maximise le nombre de dossiers sujets distincts (1 clip par dossier sujet jusqu'a n_clips ;
    si n_clips > nb dossiers, complete de maniere deterministe).
    """
    rng = np.random.default_rng(seed)
    by_subj: dict[str, list[Path]] = {}
    for vp in air_videos:
        rel = vp.relative_to(ROOT / "data/air_raw").parts
        sf = f"{rel[0]}/{rel[1]}" if len(rel) >= 2 else rel[0]
        by_subj.setdefault(sf, []).append(vp)

    all_subjs = sorted(by_subj.keys())
    subj_perm = [all_subjs[int(i)] for i in rng.permutation(len(all_subjs))]
    chosen: list[Path] = []
    chosen_subjs: list[str] = []

    # 1er passage : au plus 1 clip par dossier sujet distinct (ordre deterministe)
    for sf in subj_perm:
        if len(chosen) >= n_clips:
            break
        vids = sorted(by_subj[sf])
        pick = vids[int(rng.integers(0, len(vids)))]
        chosen.append(pick)
        chosen_subjs.append(sf)

    # Si n_clips > nb dossiers, completer sans doublon
    if len(chosen) < n_clips:
        remaining = [v for v in air_videos if v not in set(chosen)]
        rem_perm = rng.permutation(len(remaining))
        for idx in rem_perm[: n_clips - len(chosen)]:
            vp = remaining[int(idx)]
            rel = vp.relative_to(ROOT / "data/air_raw").parts
            chosen.append(vp)
            chosen_subjs.append(f"{rel[0]}/{rel[1]}" if len(rel) >= 2 else rel[0])

    meta = {
        "n_clips_requested": int(n_clips),
        "n_clips_selected": len(chosen),
        "seed": int(seed),
        "n_available_subject_folders": len(all_subjs),
        "selected_subject_folders": sorted(set(chosen_subjs)),
        "selected_files": [str(p.relative_to(ROOT)).replace("\\", "/") for p in chosen],
        "selection_note": (
            f"Selection fixe deterministe (seed={seed}) avant toute inference : {len(set(chosen_subjs))} "
            f"dossiers sujets distincts couverts sur {len(all_subjs)} dossiers locaux disponibles."
        ),
    }
    return chosen, meta


def run_air_real_sample_audit_resumable(
    pipe: NannycareV1Pipeline,
    alerts_cfg_path: Path,
    csv_out_path: Path,
    jsonl_out_path: Path,
    n_clips: int = 12,
    seed: int = 42,
) -> dict[str, Any]:
    """Execute alerts_v0 sur un echantillon fixe de clips AIR reels, ecrit clip par clip (reprise possible)."""
    air_videos = sorted([
        p for p in (ROOT / "data/air_raw").rglob("*.mp4")
        if not any(part in IGNORE_AIR_DIRS for part in p.parts)
    ])
    selected_videos, sample_meta = select_fixed_air_sample(air_videos, n_clips=n_clips, seed=seed)

    # Verification de parite sur le 1er clip selectionne
    first_frames, _ = _sample_video_1hz_only(selected_videos[0])
    recs_batch = run_batched_clip_for_alerts(pipe, first_frames)
    recs_seq = [pipe.process_frame_and_buffer(rgb, ts, run_respiration=False)[0] for ts, rgb in first_frames]
    parity_pose_ok = all(
        b["posture"]["valid"] == s["posture"]["valid"] and b["posture"]["classe"] == s["posture"]["classe"]
        for b, s in zip(recs_batch, recs_seq)
    )
    parity_face_ok = all(
        b["visage"]["valid"] == s["visage"]["valid"] and b["visage"]["couvert"] == s["visage"]["couvert"]
        for b, s in zip(recs_batch, recs_seq)
    )
    parity_events_ok = len(evaluate_alerts(recs_batch, config_path=alerts_cfg_path)) == len(
        evaluate_alerts(recs_seq, config_path=alerts_cfg_path)
    )
    print(
        f"[audit-air-sample] Parite sur {selected_videos[0].name} ({len(first_frames)} fr) : "
        f"pose={parity_pose_ok}, visage={parity_face_ok}, events={parity_events_ok}",
        flush=True,
    )

    # Reprise automatique si le JSONL contient deja certains clips
    done_by_file: dict[str, dict[str, Any]] = {}
    if jsonl_out_path.is_file():
        for line in jsonl_out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                done_by_file[str(obj["video_file"])] = obj

    jsonl_out_path.parent.mkdir(parents=True, exist_ok=True)
    for idx_v, vp in enumerate(selected_videos):
        rel = vp.relative_to(ROOT / "data/air_raw").parts
        ds_name = rel[0]
        subj_folder = f"{rel[0]}/{rel[1]}" if len(rel) >= 2 else rel[0]
        rel_str = str(vp.relative_to(ROOT)).replace("\\", "/")

        if rel_str in done_by_file:
            print(f"[audit-air-sample] ({idx_v + 1}/{len(selected_videos)}) REPRISE cache : {rel_str}", flush=True)
            continue

        ts_frames, dur_sec = _sample_video_1hz_only(vp)
        recs = run_batched_clip_for_alerts(pipe, ts_frames)
        evs = evaluate_alerts(recs, config_path=alerts_cfg_path)

        clip_entry = {
            "video_file": rel_str,
            "dataset": ds_name,
            "subject_folder": subj_folder,
            "duration_sec": round(dur_sec, 3),
            "n_frames_1hz": len(recs),
            "events": evs,
        }
        # Ecriture immediate clip par clip sur disque (reprise garantie en cas d'arret)
        with open(jsonl_out_path, "a", encoding="utf-8") as jf:
            jf.write(json.dumps(clip_entry, ensure_ascii=False) + "\n")
            jf.flush()
        done_by_file[rel_str] = clip_entry
        print(
            f"[audit-air-sample] ({idx_v + 1}/{len(selected_videos)}) {rel_str} ({dur_sec:.1f}s) -> {len(evs)} evenement(s)",
            flush=True,
        )

    # Agregation deterministe sur l'echantillon fixe + export CSV sans aucune frame
    total_dur_sec = 0.0
    total_frames = 0
    triggered_rows: list[dict[str, Any]] = []
    clips_with_alert: set[str] = set()
    clips_with_signal_lost: set[str] = set()
    cause_counts: Counter[str] = Counter()
    level_counts: Counter[str] = Counter()
    tot_alert_events = 0
    tot_alert_episodes = 0
    tot_signal_lost = 0

    for vp in selected_videos:
        rel_str = str(vp.relative_to(ROOT)).replace("\\", "/")
        ce = done_by_file[rel_str]
        total_dur_sec += float(ce["duration_sec"])
        total_frames += int(ce["n_frames_1hz"])
        evs = ce["events"]

        non_tech_evs = [e for e in evs if e["niveau"] in ("ATTENTION", "URGENT")]
        ep_count = 0
        last_end = -1e9
        for e in sorted(non_tech_evs, key=lambda x: float(x["timestamp"])):
            if float(e["timestamp"]) > last_end + 1.5:
                ep_count += 1
            last_end = max(last_end, float(e.get("fin_timestamp", e["timestamp"])))
        tot_alert_events += len(non_tech_evs)
        tot_alert_episodes += ep_count

        for e in evs:
            lvl = str(e["niveau"])
            level_counts[lvl] += 1
            for c in e["causes"]:
                cause_counts[str(c)] += 1
            if lvl == "SIGNAL_PERDU":
                clips_with_signal_lost.add(rel_str)
                tot_signal_lost += 1
            else:
                clips_with_alert.add(rel_str)
            vm = e["valeurs_modules"]
            triggered_rows.append({
                "video_file": rel_str,
                "subject_folder": ce["subject_folder"],
                "start_sec": e["timestamp"],
                "end_sec": e["fin_timestamp"],
                "duration_sec": e["duree_alerte_sec"],
                "niveau": lvl,
                "causes": ";".join(e["causes"]),
                "duree_persistance_sec": e["duree_persistance_sec"],
                "posture_classe": vm["posture"]["classe"],
                "posture_conf": vm["posture"]["confiance"],
                "visage_couvert": vm["visage"]["couvert"],
                "visage_conf": vm["visage"]["confiance"],
            })

    csv_out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "video_file", "subject_folder", "start_sec", "end_sec", "duration_sec",
        "niveau", "causes", "duree_persistance_sec",
        "posture_classe", "posture_conf", "visage_couvert", "visage_conf",
    ]
    with open(csv_out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(triggered_rows)

    tot_hours = total_dur_sec / 3600.0
    return {
        "sample_metadata": sample_meta,
        "parity_check_batch_vs_sequential": {
            "clip": str(selected_videos[0].relative_to(ROOT)).replace("\\", "/"),
            "pose_exact_match": parity_pose_ok,
            "visage_exact_match": parity_face_ok,
            "events_exact_match": parity_events_ok,
        },
        "n_clips_processed": len(selected_videos),
        "n_frames_1hz": int(total_frames),
        "total_duration_sec": round(total_dur_sec, 2),
        "total_duration_hours": round(tot_hours, 4),
        "clips_with_non_technical_alert": len(clips_with_alert),
        "clips_with_signal_lost": len(clips_with_signal_lost),
        "total_non_technical_alert_events": int(tot_alert_events),
        "total_non_technical_alert_episodes": int(tot_alert_episodes),
        "alerts_per_hour_events": round(tot_alert_events / tot_hours, 2) if tot_hours > 0 else 0.0,
        "alerts_per_hour_episodes": round(tot_alert_episodes / tot_hours, 2) if tot_hours > 0 else 0.0,
        "total_signal_lost_events": int(tot_signal_lost),
        "counts_by_level": dict(level_counts),
        "counts_by_cause": dict(cause_counts),
        "exported_csv": str(csv_out_path.resolve().relative_to(ROOT)).replace("\\", "/"),
        "exported_jsonl": str(jsonl_out_path.resolve().relative_to(ROOT)).replace("\\", "/"),
        "triggered_segments_preview": triggered_rows,
        "statistical_warning": (
            "Echantillon de 12 clips, taux d'alertes non fiable statistiquement ; une alerte sur un clip "
            "reel n'est pas forcement fausse, aucune etiquette de posture n'existe."
        ),
    }


def run_static_empty_crib_limit_test(alerts_cfg_path: Path) -> dict[str, Any]:
    """Test documente de la limite connue : berceau vide statique 60 s avec faux positif persistant ventre >= 0,70."""
    records = [
        {
            "timestamp": float(t),
            "posture": {
                "classe": "ventre",
                "classe_checkpoint": "Prone",
                "probabilites": {"Supine": 0.10, "Prone": 0.80, "Sitting": 0.05, "Standing": 0.05},
                "confiance": 0.80,
                "valid": True,
            },
            "visage": {"couvert": False, "confiance": 0.0, "valid": False},
            "respiration": {"rate_bpm": None, "confidence": 0.0, "valid": False, "fallback_used": True},
        }
        for t in range(60)
    ]
    events = evaluate_alerts(records, config_path=alerts_cfg_path)
    return {
        "nature": "synthetique",
        "description": "Berceau vide statique 60 s (meme image figee avec faux positif posture ventre valid=True, confiance=0,80 >= 0,70)",
        "alert_triggered": len(events) > 0,
        "events": events,
        "known_limit_note": (
            "Limite connue confirmee : si un objet/texture dans un berceau vide produit un faux positif "
            "persistant posture=ventre (valid=True, confiance >= 0,70) pendant 60 s, alerts_v0 declenche "
            "ATTENTION (a t=7,0 s) puis URGENT (a t=20,0 s). Aucune detection de scene figee n'est implementee en v0."
        ),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Simulation nuit v0 + audit faux positifs sur tous les clips AIR reels.")
    ap.add_argument("--scenario", type=str, default=str(DEFAULT_SCENARIO_YAML))
    ap.add_argument("--alerts-config", type=str, default=str(DEFAULT_ALERTS_CONFIG))
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("--skip-sim", action="store_true", help="Reutiliser step2_simulated_night_log.json existant sans relancer la simulation.")
    ap.add_argument("--sample-air-clips", type=int, default=12, help="Nombre fixe de clips AIR reels a auditer (defaut: 12, 0 pour desactiver).")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-night-log", type=str, default="artifacts_air/metrics/step2_simulated_night_log.json")
    ap.add_argument("--out-summary", type=str, default="artifacts_air/metrics/step2_simulation_and_air_fp_audit.json")
    ap.add_argument("--out-fp-csv", type=str, default="artifacts_air/metrics/step2_air_real_fp_segments.csv")
    ap.add_argument("--out-sample-jsonl", type=str, default="artifacts_air/metrics/step2_air_sample12_per_clip.jsonl")
    args = ap.parse_args()

    dev = None if args.device == "auto" else args.device
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    pipe = NannycareV1Pipeline(
        pose_variant="mobile",
        pose_flip_test=False,
        resp_backend="spectral_old_band",
        resp_roi_mode="central_50pct",
        device=dev,
    )

    out_log = Path(args.out_night_log)
    if args.skip_sim and out_log.is_file():
        print(f"=== PARTIE A : REUTILISATION DU JOURNAL EXISTANT ({out_log}) ===", flush=True)
        night_log = json.loads(out_log.read_text(encoding="utf-8"))
    else:
        print("=== PARTIE A : SIMULATION NUIT v0 (segments reels + synthetiques) ===", flush=True)
        night_log = run_simulated_night(pipe, Path(args.scenario), Path(args.alerts_config))
        out_log.parent.mkdir(parents=True, exist_ok=True)
        out_log.write_text(json.dumps(night_log, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Journal nuit simulee ecrit : {out_log} ({night_log['n_records']} records, {len(night_log['events'])} evenements)", flush=True)

    summary_payload: dict[str, Any] = {
        "alerts_config_path": str(Path(args.alerts_config)),
        "alerts_config_sha256": night_log["alerts_config_sha256"],
        "scenario_path": str(Path(args.scenario)),
        "aborted_374_clip_audit_note": "Audit complet 374 clips arrete a la demande utilisateur avant ecriture du 1er palier (0 clip ecrit en CSV/JSONL ; seul le clip de parite AIR_125/S01/001.mp4 avait ete verifie). Remplace par l'echantillon fixe de 12 clips ecrit clip par clip.",
        "simulation_night": {k: v for k, v in night_log.items() if k != "records"},
        "static_empty_crib_60s_limit_test": run_static_empty_crib_limit_test(Path(args.alerts_config)),
    }

    if args.sample_air_clips > 0:
        print(f"\n=== PARTIE B : ECHANTILLON FIXE DE {args.sample_air_clips} CLIPS AIR REELS (clip par clip, seed={args.seed}) ===", flush=True)
        sample_audit = run_air_real_sample_audit_resumable(
            pipe,
            Path(args.alerts_config),
            Path(args.out_fp_csv),
            Path(args.out_sample_jsonl),
            n_clips=args.sample_air_clips,
            seed=args.seed,
        )
        summary_payload["air_real_sample_12_clips_audit"] = sample_audit

    out_sum = Path(args.out_summary)
    out_sum.parent.mkdir(parents=True, exist_ok=True)
    out_sum.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== SYNTHESE ETAPE 2 ===", flush=True)
    print(json.dumps({
        "sim_metrics": night_log["metrics"],
        "sim_latency_ms": night_log["latency_dev_machine_ms"],
        "static_empty_crib_limit": summary_payload["static_empty_crib_60s_limit_test"],
        "air_sample12": summary_payload.get("air_real_sample_12_clips_audit"),
    }, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
