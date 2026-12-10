"""Etape 3.3 — Rendu de la variante ROI berceau fixe (`data/demo_5min/journal_roi.json`).

Regles strictes :
- Ne modifie NI `data/demo_5min/journal.json`, NI la video MP4, NI aucun modele, seuil ou regle alerts_v0.
- Applique `roi_berceau` (trace dans `configs/demo5min.yaml`) UNIQUEMENT aux frames reelles AIR
  (`ch_kind == "real"` et `simule == False`).
- Les segments injectes (`covered_face_patch`, `prone_syrip_image`, `frozen_frames`) gardent
  STRICTEMENT l'image entiere (`bbox_xywh=None`).
- Recalcule pose et visage a 5 Hz avec la boite ; posture et alertes alerts_v0 a 1 Hz ;
  conserve les fenetres respiration inchangees de `journal.json`.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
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
    load_demo5min_config,
    resolve_pose_bbox_for_frame,
    validate_no_injection_overlaps_cut,
    verify_demo5min_outputs,
)
from nannycare.demo_export_v0 import normalize_face_landmarks, normalize_pose_keypoints
from nannycare.models.face_infanface import estimate_face_box_from_pose
from nannycare.pipeline_v1 import NannycareV1Pipeline

DEMO_DIR = ROOT / "data/demo_5min"
REVIEW_DIR = ROOT / "data/demo5min/_review"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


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
    while len(frames) < n_target_frames:
        frames.append(frames[-1].copy())
    return frames


def compute_variant_metrics(journal: dict[str, Any], min_score_rel: float = 0.30, max_jump_frac: float = 0.15) -> dict[str, Any]:
    """Calcule les metriques comparatives exigees en Etape 3.3 (sans masquer aucun chiffre defavorable)."""
    recs = journal.get("records", [])
    p5 = journal.get("pose_5hz", [])
    evs = journal.get("events", [])
    inj = journal.get("injected_events", [])
    n_recs = max(len(recs), 1)

    pts_ge_030_per_rec = [
        sum(1 for pt in (r.get("pose") or {}).get("keypoints_17", []) if float(pt[2]) >= min_score_rel)
        if r.get("pose_valid") else 0
        for r in recs
    ]
    pose_confs = [float((r.get("pose") or {}).get("confidence", 0.0)) for r in recs]
    p_valid = sum(1 for r in recs if (r.get("posture") or {}).get("valid") is True)
    v_valid = sum(1 for r in recs if (r.get("visage") or {}).get("valid") is True)
    r_valid = sum(1 for r in recs if (r.get("respiration") or {}).get("valid") is True)

    # 30 instants fixes (5, 15, ..., 295)
    rec_by_t = {int(round(float(r["timestamp"]))): r for r in recs}
    inst_pts_ge03 = [
        sum(1 for pt in (rec_by_t[t].get("pose") or {}).get("keypoints_17", []) if float(pt[2]) >= min_score_rel)
        if t in rec_by_t and rec_by_t[t].get("pose_valid") else 0
        for t in range(5, 300, 10)
    ]

    # Taux de saut > 15 % de largeur entre echantillons 5 Hz consecutifs (valides)
    n_trans = max(len(p5) - 1, 1)
    n_jumps = 0
    for i in range(len(p5) - 1):
        a, b = p5[i], p5[i + 1]
        if a.get("valid") and b.get("valid"):
            pa = np.asarray(a["keypoints_17"], dtype=np.float64)
            pb = np.asarray(b["keypoints_17"], dtype=np.float64)
            vis = (pa[:, 2] > 0.05) & (pb[:, 2] > 0.05)
            if np.any(vis):
                dist_w = np.hypot(pb[vis, 0] - pa[vis, 0], (pb[vis, 1] - pa[vis, 1]) * (720.0 / 1280.0))
                if np.any(dist_w > max_jump_frac):
                    n_jumps += 1

    lat = (journal.get("meta") or {}).get("latency") or {}
    return {
        "variant_id": (journal.get("meta") or {}).get("pose_variant_id", "full"),
        "mean_pose_conf": round(float(np.mean(pose_confs)), 4),
        "mean_pts_ge_030_all_300s": round(float(np.mean(pts_ge_030_per_rec)), 2),
        "mean_pts_ge_030_30_instants": round(float(np.mean(inst_pts_ge03)), 2),
        "posture_valid_pct": round(100.0 * p_valid / n_recs, 2),
        "visage_valid_pct": round(100.0 * v_valid / n_recs, 2),
        "respiration_valid_pct": round(100.0 * r_valid / n_recs, 2),
        "jump_gt_15pct_count": int(n_jumps),
        "jump_gt_15pct_rate_pct": round(100.0 * n_jumps / n_trans, 2),
        "n_events": len(evs),
        "events": [
            {
                "timestamp": e["timestamp"],
                "niveau": e["niveau"],
                "causes": e["causes"],
                "delai_depuis_injection_sec": e.get("delai_depuis_injection_sec"),
                "non_injectee": e.get("non_injectee"),
            }
            for e in evs
        ],
        "injected_events": inj,
        "latency_dev_machine_ms": {
            "pose_mean_ms": lat.get("pose_mean_ms"),
            "face_mean_ms": lat.get("face_mean_ms"),
            "frame_to_decision_mean_ms": lat.get("frame_to_decision_mean_ms"),
            "frame_to_decision_p95_ms": lat.get("frame_to_decision_p95_ms"),
        },
    }


def run_roi_export(config_path: Path, demo_dir: Path, device: str | None) -> dict[str, Any]:
    cfg, demo_cfg_sha = load_demo5min_config(config_path)
    roi_map = cfg.get("roi_berceau") or {}
    clips_cfg = cfg["source_sequence"]["clips"]
    missing = [cl["id"] for cl in clips_cfg if cl["id"] not in roi_map]
    if missing:
        raise RuntimeError(
            f"Boites roi_berceau manquantes dans {config_path} pour : {missing}. "
            "Executez d'abord `python scripts/pick_crib_box.py` pour tracer les boites."
        )

    cuts_all = [float(c) for c in cfg["cuts_sec"]]
    chapters_all = cfg["chapters"]
    overlap_errs = validate_no_injection_overlaps_cut(chapters_all, cuts_all)
    if overlap_errs:
        raise ValueError("Configuration invalide : " + " ; ".join(overlap_errs))

    orig_journal_path = demo_dir / "journal.json"
    orig_sha_before = _sha256(orig_journal_path)
    orig_journal = json.loads(orig_journal_path.read_text(encoding="utf-8"))
    video_path = demo_dir / orig_journal["meta"]["video_filename"]

    fps = float(cfg["export_fps"])
    dst_w = int(cfg["export_width"])
    dst_h = int(cfg["export_height"])
    overlay_step = max(1, int(round(fps / float(cfg["overlay_hz"]))))  # 3 frames = 5 Hz
    sec_step = max(1, int(round(fps)))                                 # 15 frames = 1 Hz
    total_dur = float(cfg["total_duration_sec"])
    n_total_frames = int(round(total_dur * fps))

    clip_frames_map: dict[str, list[np.ndarray]] = {
        cl["id"]: _load_clip_frames_15fps(ROOT / cl["video"], int(round(cl["duration_sec"] * fps)))
        for cl in clips_cfg
    }
    syrip_imgs: dict[str, np.ndarray] = {}
    for ch in chapters_all:
        if ch.get("kind") == "prone_syrip_image":
            bgr = cv2.imread(str(ROOT / ch["image_path"]))
            syrip_imgs[ch["id"]] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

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
    rng = np.random.default_rng(int(cfg["seed"]))

    def _raw_real_frame_at(abs_t: float) -> tuple[np.ndarray, str]:
        for cl in clips_cfg:
            c0 = float(cl["start_sec"])
            c1 = c0 + float(cl["duration_sec"])
            if c0 - 1e-6 <= abs_t < c1 - 1e-6:
                local_f = min(len(clip_frames_map[cl["id"]]) - 1, max(0, int(round((abs_t - c0) * fps))))
                return clip_frames_map[cl["id"]][local_f], cl["id"]
        last_cl = clips_cfg[-1]
        return clip_frames_map[last_cl["id"]][-1], last_cl["id"]

    orig_recs_by_t = {int(round(float(r["timestamp"]))): r for r in orig_journal["records"]}
    pose_5hz: list[dict[str, Any]] = []
    face_5hz: list[dict[str, Any]] = []
    records_1hz: list[dict[str, Any]] = []
    injected_raw = [
        {
            "segment": str(ch["id"]),
            "cause": ch.get("cause"),
            "start_sec": float(ch["start_sec"]),
            "end_sec": float(ch["end_sec"]),
            "expected_levels": list(ch.get("expected_levels", [])),
        }
        for ch in chapters_all
        if bool(ch.get("simule", False))
    ]

    last_known_patch_head_box: list[float] | None = None
    frozen_ref_frame: np.ndarray | None = None
    prev_ch_id: str | None = None
    prev_clip_id: str | None = None

    lat_pose_ms: list[float] = []
    lat_posture_ms: list[float] = []
    lat_face_ms: list[float] = []
    lat_f2d_ms: list[float] = []
    roi_applied_count = 0
    full_frame_injected_count = 0

    for f_i in range(n_total_frames):
        rel_t = f_i / fps
        ch = chapter_at_time(chapters_all, rel_t)
        ch_id = str(ch["id"])
        ch_kind = str(ch["kind"])
        is_simule = bool(ch.get("simule", False))
        raw_real, clip_id = _raw_real_frame_at(rel_t)

        if prev_clip_id is not None and clip_id != prev_clip_id:
            last_known_patch_head_box = None
        prev_clip_id = clip_id

        if prev_ch_id is not None and ch_id != prev_ch_id:
            frozen_ref_frame = raw_real.copy() if ch_kind == "frozen_frames" else None
            if ch_kind != "covered_face_patch":
                last_known_patch_head_box = None
        prev_ch_id = ch_id

        # Reproduire exactement la meme sequence de frames (memes tirages RNG que journal.json)
        if ch_kind == "real":
            frame_orig = raw_real
        elif ch_kind == "covered_face_patch":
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

        if f_i % overlay_step == 0:
            h_o, w_o = frame_orig.shape[:2]
            # Regle stricte : ROI berceau UNIQUEMENT sur les frames reelles AIR ; None sur TOUS les segments injectes
            pose_bbox_src = resolve_pose_bbox_for_frame(
                ch_kind=ch_kind,
                is_simule=is_simule,
                clip_id=clip_id,
                roi_berceau_map=roi_map,
                src_w=w_o,
                src_h=h_o,
                dst_w=dst_w,
                dst_h=dst_h,
            )
            if pose_bbox_src is not None:
                roi_applied_count += 1
            elif is_simule:
                full_frame_injected_count += 1

            t_p0 = time.perf_counter()
            pose_out = pipe.pose_estimator.predict(frame_orig, bbox_xywh=pose_bbox_src)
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

                # Fenetres respiration strictement inchangees (copiees depuis journal.json)
                sec_int = int(round(rel_t))
                resp_dict = copy.deepcopy(orig_recs_by_t[sec_int]["respiration"])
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
                    "pose_roi_used": pose_bbox_src is not None,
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

    t_a0 = time.perf_counter()
    raw_events = evaluate_alerts(records_1hz, config_path=DEFAULT_ALERTS_CONFIG)
    dt_alerts_ms = (time.perf_counter() - t_a0) * 1000.0
    events_annotated, injected_summary = annotate_demo5min_events(raw_events, injected_raw)

    meta_roi = copy.deepcopy(orig_journal["meta"])
    meta_roi["scenario_id"] = "demo_5min_nannycare_roi_berceau"
    meta_roi["pose_variant_id"] = "roi"
    meta_roi["pose_variant_label"] = "ROI berceau (caméra fixe, non évaluée sur SyRIP)"
    meta_roi["demo_config_sha256"] = demo_cfg_sha
    meta_roi["roi_berceau_1280x720"] = roi_map
    meta_roi["roi_frames_applied_5hz"] = roi_applied_count
    meta_roi["full_frame_injected_5hz"] = full_frame_injected_count
    meta_roi["latency"] = {
        "note": "machine de developpement, non mesure sur cible embarquee",
        "device": str(pipe.device),
        "pose_mean_ms": round(float(np.mean(lat_pose_ms)), 2) if lat_pose_ms else 0.0,
        "pose_p95_ms": round(float(np.percentile(lat_pose_ms, 95)), 2) if lat_pose_ms else 0.0,
        "posture_mean_ms": round(float(np.mean(lat_posture_ms)), 2) if lat_posture_ms else 0.0,
        "face_mean_ms": round(float(np.mean(lat_face_ms)), 2) if lat_face_ms else 0.0,
        "face_p95_ms": round(float(np.percentile(lat_face_ms, 95)), 2) if lat_face_ms else 0.0,
        "frame_to_decision_mean_ms": round(float(np.mean(lat_f2d_ms)), 2) if lat_f2d_ms else 0.0,
        "frame_to_decision_p95_ms": round(float(np.percentile(lat_f2d_ms, 95)), 2) if lat_f2d_ms else 0.0,
        "respiration_window_mean_ms": orig_journal["meta"]["latency"].get("respiration_window_mean_ms"),
        "alerts_v0_total_ms": round(float(dt_alerts_ms), 3),
    }

    journal_roi = {
        "meta": meta_roi,
        "chapters": orig_journal["chapters"],
        "cuts": orig_journal["cuts"],
        "records": records_1hz,
        "pose_5hz": pose_5hz,
        "face_5hz": face_5hz,
        "motion_signal_4hz": orig_journal["motion_signal_4hz"],
        "respiration_reference": orig_journal["respiration_reference"],
        "events": events_annotated,
        "injected_events": injected_summary,
    }
    roi_journal_path = demo_dir / "journal_roi.json"
    roi_journal_path.write_text(json.dumps(journal_roi, indent=2, ensure_ascii=False), encoding="utf-8")

    # Verification automatique stricte + preuve que journal.json original n'a pas bouge
    vcheck = verify_demo5min_outputs(
        video_path=video_path,
        journal_path=roi_journal_path,
        expected_duration_sec=total_dur,
        expected_w=dst_w,
        expected_h=dst_h,
        expected_fps=fps,
    )
    orig_sha_after = _sha256(orig_journal_path)
    if orig_sha_before != orig_sha_after:
        raise RuntimeError("ERREUR CRITIQUE : journal.json original modifie !")

    disp = cfg["display"]
    comp = {
        "ok": vcheck["ok"],
        "errors": vcheck["errors"],
        "orig_journal_sha256": orig_sha_after,
        "orig_journal_unchanged": True,
        "roi_journal_sha256": _sha256(roi_journal_path),
        "full_frame": compute_variant_metrics(orig_journal, float(disp["min_keypoint_score_reliable"]), float(disp["max_interp_jump_frac_w"])),
        "roi_berceau": compute_variant_metrics(journal_roi, float(disp["min_keypoint_score_reliable"]), float(disp["max_interp_jump_frac_w"])),
    }
    REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    (REVIEW_DIR / "roi_vs_full_comparison.json").write_text(json.dumps(comp, indent=2, ensure_ascii=False), encoding="utf-8")
    return comp


def main() -> None:
    ap = argparse.ArgumentParser(description="Exporte journal_roi.json avec boite de berceau fixe (Etape 3).")
    ap.add_argument("--config", type=str, default=str(DEFAULT_DEMO5MIN_CONFIG))
    ap.add_argument("--demo-dir", type=str, default=str(DEMO_DIR))
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = ap.parse_args()

    dev = None if args.device == "auto" else args.device
    comp = run_roi_export(Path(args.config), Path(args.demo_dir), device=dev)
    print(json.dumps(comp, indent=2, ensure_ascii=False))
    if not comp["ok"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
