"""Export des fichiers de demonstration locaux (Scenario 1 et Scenario 2) dans data/demo/.

Regles strictes :
- Aucune modification de modele, seuil ou regle d'alerte.
- Inference sur les frames ORIGINALES (non floutees) ; floutage visage applique UNIQUEMENT
  a l'encodage de la video exportee (960x540, 15 fps, H.264, sans audio, < 25 Mo).
- Version non floutee produite UNIQUEMENT avec `--no-blur` sous le nom `*_NON_FLOUTE.mp4`.
- Par defaut, rien n'est dessine dans la video : le journal JSON fournit les points normalises
  [0, 1] (17 pose + 68 visage), les etats et les alertes `alerts_v0`.
- Supporte `--preview-sec 10` pour exporter d'abord un apercu de 10 s avant l'export complet.
"""
from __future__ import annotations

import argparse
import json
import sys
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

from eval_step2_face import INF_IMG_DIR, INF_TEST_CSV, _apply_synthetic_nose_mouth_occlusion
from nannycare.alerts_v0 import DEFAULT_ALERTS_CONFIG, evaluate_alerts, load_alerts_v0_config
from nannycare.demo_export_v0 import (
    apply_face_blur_and_measure,
    attach_event_delays,
    compute_face_blur_box,
    letterbox_frame_rgb,
    normalize_face_landmarks,
    normalize_pose_keypoints,
    resolve_blur_box_with_fallback,
    sha256_file,
    summarize_blur_measurements,
    verify_demo_outputs,
    write_h264_mp4,
)
from nannycare.models.respiration_v1 import DEFAULT_RESPIRATION_CONFIG, load_respiration_v1_config
from nannycare.pipeline_v1 import NannycareV1Pipeline
from nannycare.signal_utils import detect_breath_peaks, window_resp_rate_from_peaks

# Chemins figes dans docs/demo_assets_selection.md (ecrits AVANT tout export)
SCEN1_VIDEO = ROOT / "data/air_raw/AIR_400/S02/1.mp4"
SCEN1_HDF5_RAW = ROOT / "data/air_raw/AIR_400/S02/out/1.hdf5"
SCEN1_HDF5_CLEANED = ROOT / "data/processed_air/cleaned_hdf5/AIR400_S02_1.npz"

SCEN2_VENTRE_IMG = ROOT / "data/syrip/SyRIP_Posture/SyRIP_Posture/images/validate100/test82.jpg"
SCEN2_COUVERT_OK_NAME = "google/google-36.png"
SCEN2_COUVERT_MISS_NAME = "youtube/youtube-38.png"

EXPORT_W, EXPORT_H, EXPORT_FPS = 960, 540, 15.0


def _load_copied_dev_latencies() -> dict[str, Any]:
    """Copie (sans re-mesurer) les latences machine de developpement de l'Etape 2."""
    sim_path = ROOT / "artifacts_air/metrics/step2_simulated_night_log.json"
    sim = json.loads(sim_path.read_text(encoding="utf-8"))
    lat = sim["latency_dev_machine_ms"]
    return {
        "note": "machine de developpement, non mesure sur cible embarquee (copie de step2_simulated_night_log.json, non re-mesure)",
        "frame_to_decision_mean_ms": lat["frame_to_decision_pose_posture_visage"]["mean_ms"],
        "frame_to_decision_p95_ms": lat["frame_to_decision_pose_posture_visage"]["p95_ms"],
        "alerts_v0_per_frame_ms": lat["alerts_v0_eval_per_frame_ms"],
        "full_chain_no_resp_mean_ms": lat["full_chain_no_resp"]["mean_ms"],
        "full_chain_with_resp_window_mean_ms": lat["full_chain_with_resp_window"]["mean_ms"],
    }


def _build_hdf5_reference_1hz(duration_sec: int) -> dict[str, Any]:
    """Reechantillonne la trace HDF5 nettoyee a 1 Hz (+ frequence de reference fenetre 30 s)."""
    z = np.load(SCEN1_HDF5_CLEANED)
    sig = np.asarray(z["signal"], dtype=np.float64)
    fs = float(z["fs_hz"])
    t0 = float(z["t0"])
    peak_t = t0 + detect_breath_peaks(sig, fs)

    sig_norm = (sig - float(np.mean(sig))) / max(float(np.std(sig)), 1e-6)
    trace = []
    for sec in range(duration_sec):
        idx = min(len(sig_norm) - 1, max(0, int(round((float(sec) - t0) * fs))))
        ref_bpm = None
        if sec >= 29:
            wr = window_resp_rate_from_peaks(
                peak_t, max(0.0, float(sec + 1) - 30.0), float(sec + 1),
                context_sec=30.0, max_pause_sec=6.0, bpm_range=(10.0, 90.0),
            )
            if np.isfinite(wr["rate_bpm"]) and wr["active_fraction"] >= 0.5:
                ref_bpm = round(float(wr["rate_bpm"]), 2)
        trace.append({
            "timestamp": float(sec),
            "waveform_norm": round(float(sig_norm[idx]), 4),
            "ref_rate_bpm": ref_bpm,
        })
    return {
        "source_hdf5_sha256": sha256_file(SCEN1_HDF5_RAW),
        "sample_hz": 1.0,
        "note": "seuils calibres sur toutes les donnees, ce clip n'est pas un test independant",
        "trace_1hz": trace,
    }


def _infer_frame_and_record(
    pipe: NannycareV1Pipeline,
    frame_rgb: np.ndarray,
    timestamp_sec: float,
    simule: bool,
    segment_id: str,
    resp_buffer_rgb: np.ndarray | None,
    resp_fps: float,
    run_respiration: bool,
    static_images_mode: bool,
) -> tuple[dict[str, Any], list[int] | None]:
    """Execute l'inference sur frame ORIGINALE non floutee et construit le record normalise + zone de flou."""
    h, w = frame_rgb.shape[:2]
    pose_out = pipe.pose_estimator.predict(frame_rgb, bbox_xywh=None)
    if pose_out["valid"]:
        posture_raw = pipe.posture_classifier.predict(pose_out["keypoints_xy"], pose_out["scores"])
        from nannycare.models.face_infanface import estimate_face_box_from_pose
        fbox = estimate_face_box_from_pose(pose_out["keypoints_xy"], pose_out["scores"], w, h)
        face_raw = pipe.face_estimator.predict(frame_rgb, bbox_xywh=fbox) if fbox is not None else None
    else:
        posture_raw = {
            "classe": "inconnue",
            "classe_checkpoint": None,
            "probabilites": {c: 0.0 for c in ("Supine", "Prone", "Sitting", "Standing")},
            "confiance": 0.0,
            "valid": False,
        }
        face_raw = None

    # Normalisation des coordonnees dans [0, 1] par rapport au cadre 960x540 exporte
    pose_kpts_norm = normalize_pose_keypoints(
        pose_out["keypoints_xy"], pose_out["scores"], w, h, EXPORT_W, EXPORT_H, valid=bool(pose_out["valid"])
    )
    face_valid = bool(face_raw is not None and face_raw["valid"])
    face_pts_norm = normalize_face_landmarks(
        face_raw["reperes_68"] if face_raw is not None else np.zeros((68, 2)),
        w, h, EXPORT_W, EXPORT_H, valid=face_valid,
    )
    face_scores = (
        [round(float(s), 4) for s in face_raw["scores_reperes"]]
        if face_raw is not None
        else [0.0] * 68
    )

    # Respiration
    if static_images_mode:
        resp_dict = {
            "rate_bpm": None,
            "confidence": 0.0,
            "valid": False,
            "fallback_used": True,
            "status": "indisponible",
            "reason": "images fixes",
        }
    elif timestamp_sec < 30.0 - 1e-6:
        resp_dict = {
            "rate_bpm": None,
            "confidence": 0.0,
            "valid": False,
            "fallback_used": True,
            "status": "en_attente",
            "reason": "en attente (30 s d'historique requis)",
        }
    elif run_respiration and resp_buffer_rgb is not None and len(resp_buffer_rgb) >= 16:
        rr = pipe.resp_estimator.estimate_window(resp_buffer_rgb, fps=resp_fps, roi_box_xywh=None)
        resp_dict = {
            "rate_bpm": round(float(rr["rate_bpm"]), 2) if rr["rate_bpm"] is not None else None,
            "confidence": round(float(rr["confidence"]), 4),
            "valid": bool(rr["valid"]),
            "fallback_used": bool(rr["fallback_used"]),
            "status": "valide" if rr["valid"] else "repli",
            "reason": None if rr["valid"] else "confiance_ou_mouvement_hors_seuil",
        }
    else:
        resp_dict = {
            "rate_bpm": None,
            "confidence": 0.0,
            "valid": False,
            "fallback_used": True,
            "status": "en_attente",
            "reason": "entre_deux_fenetres",
        }

    record = {
        "timestamp": round(float(timestamp_sec), 3),
        "simule": bool(simule),
        "segment": str(segment_id),
        "pose_valid": bool(pose_out["valid"]),
        "pose": {
            "valid": bool(pose_out["valid"]),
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
            "couvert": bool(face_raw["couvert"]) if face_raw is not None else False,
            "confiance": round(float(face_raw["confiance"]), 4) if face_raw is not None else 0.0,
            "valid": face_valid,
        },
        "respiration": resp_dict,
    }

    # Zone de flou visage calculee sur la frame originale (convertie ensuite au repere 960x540)
    blur_box_src = compute_face_blur_box(
        w, h,
        face_pts_68=face_raw["reperes_68"] if face_raw is not None else None,
        face_valid=face_valid,
        pose_kpts_17=pose_out["keypoints_xy"],
        pose_scores_17=pose_out["scores"],
        pose_valid=bool(pose_out["valid"]),
    )
    return record, blur_box_src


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


def export_scenario_1(
    pipe: NannycareV1Pipeline,
    out_dir: Path,
    preview_sec: float | None,
    no_blur: bool,
    copied_lat: dict[str, Any],
    alerts_sha: str,
    resp_sha: str,
) -> dict[str, Any]:
    """Exporte le Scenario 1 : Nuit calme, vrai clip (`AIR_400/S02/1.mp4`, 60 s ou preview 10 s)."""
    dur_target = int(round(min(60.0, preview_sec))) if preview_sec is not None else 60

    # Lire toutes les frames source de la video AIR_400/S02/1.mp4 (10 fps natif)
    cap = cv2.VideoCapture(str(SCEN1_VIDEO))
    if not cap.isOpened():
        raise FileNotFoundError(SCEN1_VIDEO)
    fps_src = float(cap.get(cv2.CAP_PROP_FPS)) or 10.0
    src_frames: list[np.ndarray] = []
    max_src_frames = int(round(dur_target * fps_src)) + 2
    while len(src_frames) < max_src_frames:
        ok, bgr = cap.read()
        if not ok:
            break
        src_frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()

    if hasattr(pipe.resp_estimator, "reset_state"):
        pipe.resp_estimator.reset_state()

    # 1. Inference 1 Hz sur frames ORIGINALES non floutees + stockage de la boite de flou par seconde
    records: list[dict[str, Any]] = []
    blur_box_by_sec: list[list[int] | None] = []
    step_4hz = max(1, int(round(fps_src / 4.0)))
    eff_4hz = fps_src / float(step_4hz)
    frames_4hz = src_frames[::step_4hz]
    resp_buf_len = max(16, int(round(30.0 * eff_4hz)))
    last_resp_valid_dict: dict[str, Any] | None = None

    for sec in range(dur_target):
        src_idx = min(len(src_frames) - 1, int(round(sec * fps_src)))
        frame_orig = src_frames[src_idx]
        # Fenetre respiratoire evaluee a t=30, 35, 40, 45, 50, 55 (pas 5 s) et propagee entre deux pas
        run_resp = (sec >= 30) and ((sec - 30) % 5 == 0)
        buf_arr = None
        if run_resp:
            end_4 = min(len(frames_4hz), int(round((sec + 1) * eff_4hz)))
            if end_4 >= resp_buf_len:
                buf_arr = np.stack(frames_4hz[end_4 - resp_buf_len:end_4], axis=0)
            else:
                run_resp = False

        rec, blur_box_src = _infer_frame_and_record(
            pipe, frame_orig, float(sec),
            simule=False, segment_id="seg_nuit_calme",
            resp_buffer_rgb=buf_arr, resp_fps=eff_4hz,
            run_respiration=run_resp, static_images_mode=False,
        )
        if sec >= 30:
            if run_resp:
                last_resp_valid_dict = rec["respiration"]
            elif last_resp_valid_dict is not None:
                rec["respiration"] = dict(last_resp_valid_dict)
        records.append(rec)
        blur_box_by_sec.append(blur_box_src)

    # 2. Calcul des alertes v0 sur les records
    events = evaluate_alerts(records, config_path=DEFAULT_ALERTS_CONFIG)

    # 3. Preparation des frames exportees 960x540 @ 15 fps (floutees par defaut, repli sans jamais laisser net)
    n_out_frames = int(round(dur_target * EXPORT_FPS))
    out_frames: list[np.ndarray] = []
    blur_stats: list[dict[str, Any]] = []
    last_known_box_dst: list[int] | None = None
    for f_i in range(n_out_frames):
        t_sec = f_i / EXPORT_FPS
        src_idx = min(len(src_frames) - 1, int(round(t_sec * fps_src)))
        sec_idx = min(dur_target - 1, int(t_sec))
        canvas, lb = letterbox_frame_rgb(src_frames[src_idx], EXPORT_W, EXPORT_H)
        if not no_blur:
            raw_box_dst = _map_box_to_letterbox(blur_box_by_sec[sec_idx], lb)
            box_dst, box_src_kind = resolve_blur_box_with_fallback(
                raw_box_dst, last_known_box_dst, EXPORT_W, EXPORT_H
            )
            if box_src_kind == "detected":
                last_known_box_dst = list(box_dst)
            canvas, bstat = apply_face_blur_and_measure(canvas, box_dst)
            if bstat is not None:
                bstat["box_source"] = box_src_kind
                blur_stats.append(bstat)
        out_frames.append(canvas)

    out_dir.mkdir(parents=True, exist_ok=True)
    vid_name = "demo_NON_FLOUTE.mp4" if no_blur else "demo.mp4"
    video_path = out_dir / vid_name
    journal_path = out_dir / "journal.json"

    write_h264_mp4(out_frames, video_path, fps=EXPORT_FPS)
    blur_check_meta = summarize_blur_measurements(None if no_blur else blur_stats)

    journal = {
        "meta": {
            "scenario_id": "scenario_1_nuit_calme",
            "scenario_title": "Scénario 1 — Nuit calme, vrai clip (AIR-400)",
            "selection_note": (
                "clip choisi par règle écrite d'avance : zéro alerte et nombre maximal de fenêtres "
                "respiratoires valides ; non représentatif ; seuils calibrés sur toutes les données"
            ),
            "render_mode": "rendu hors ligne",
            "duration_sec": float(dur_target),
            "fps": float(EXPORT_FPS),
            "resolution": [EXPORT_W, EXPORT_H],
            "blurred_video": not no_blur,
            "blur_check": blur_check_meta,
            "preview_only": preview_sec is not None,
            "alerts_config_sha256": alerts_sha,
            "respiration_config_sha256": resp_sha,
            "latency_dev_machine_ms": copied_lat,
            "limits_notice": [
                "Prototype académique, pas un dispositif médical, aucune interprétation clinique.",
                "Domaine IR non évalué pour les modèles de posture et visage (entraînés/évalués sur RGB).",
                "Respiration : signal secondaire, 30 s d'historique requis, ne déclenche pas d'alerte seul.",
                "Seuils respiratoires calibrés sur toutes les données disponibles : ce clip n'est pas un test indépendant.",
            ],
        },
        "records": records,
        "events": events,
        "respiration_reference": _build_hdf5_reference_1hz(dur_target),
    }
    journal_path.write_text(json.dumps(journal, indent=2, ensure_ascii=False), encoding="utf-8")

    check = verify_demo_outputs(
        video_path, journal_path,
        expected_simule=False,
        blur_measurements=None if no_blur else blur_stats,
    )
    return check


def export_scenario_2(
    pipe: NannycareV1Pipeline,
    out_dir: Path,
    preview_sec: float | None,
    no_blur: bool,
    copied_lat: dict[str, Any],
    alerts_sha: str,
    resp_sha: str,
) -> dict[str, Any]:
    """Exporte le Scenario 2 : Evenements simules (ordre exact a/b/c/d, tout synthetique, seed=42)."""
    rng = np.random.default_rng(42)
    noise_sigma = 2.0

    # Charger images sources figees dans docs/demo_assets_selection.md
    img_ventre = cv2.cvtColor(cv2.imread(str(SCEN2_VENTRE_IMG)), cv2.COLOR_BGR2RGB)
    inf_df = pd.read_csv(INF_TEST_CSV)

    def _make_occ(img_name: str, style: str) -> np.ndarray:
        row = inf_df[inf_df["image_name"] == img_name].iloc[0]
        rgb = cv2.cvtColor(cv2.imread(str(INF_IMG_DIR / img_name)), cv2.COLOR_BGR2RGB)
        pts = row.iloc[4:].to_numpy(dtype=np.float32).reshape(68, 2)
        occ, _ = _apply_synthetic_nose_mouth_occlusion(rgb, pts, rng, style=style)
        return occ

    img_couvert_ok = _make_occ(SCEN2_COUVERT_OK_NAME, style="dark_cloth")
    img_couvert_miss = _make_occ(SCEN2_COUVERT_MISS_NAME, style="light_blanket")
    img_black = np.zeros((EXPORT_H, EXPORT_W, 3), dtype=np.uint8)

    full_segments = [
        {"segment": "seg_a_ventre", "duration": 30, "base_img": img_ventre, "add_noise": True,
         "cause": "posture_ventre", "expected_levels": ["ATTENTION", "URGENT"]},
        {"segment": "seg_b_visage_couvert_detecte", "duration": 25, "base_img": img_couvert_ok, "add_noise": True,
         "cause": "visage_couvert", "expected_levels": ["URGENT"]},
        {"segment": "seg_c_visage_couvert_manque", "duration": 25, "base_img": img_couvert_miss, "add_noise": True,
         "cause": "visage_couvert", "expected_levels": ["URGENT"]},
        {"segment": "seg_d_signal_perdu", "duration": 75, "base_img": img_black, "add_noise": False,
         "cause": "perte_signal_posture_et_visage", "expected_levels": ["SIGNAL_PERDU"]},
    ]

    max_total_sec = int(round(preview_sec)) if preview_sec is not None else sum(s["duration"] for s in full_segments)

    records: list[dict[str, Any]] = []
    injected_raw: list[dict[str, Any]] = []
    out_frames: list[np.ndarray] = []
    blur_stats: list[dict[str, Any]] = []

    cur_sec = 0
    for seg in full_segments:
        if cur_sec >= max_total_sec:
            break
        seg_dur = min(int(seg["duration"]), max_total_sec - cur_sec)
        s0 = float(cur_sec)
        s1 = float(cur_sec + seg_dur)
        injected_raw.append({
            "segment": seg["segment"],
            "cause": seg["cause"],
            "start_sec": s0,
            "end_sec": s1,
            "expected_levels": seg["expected_levels"],
        })

        base_img = seg["base_img"]
        do_noise = bool(seg["add_noise"])
        # Reinitialiser la derniere boite connue a chaque changement de segment/image synthetique
        last_known_box_dst: list[int] | None = None

        for local_s in range(seg_dur):
            ts = float(cur_sec + local_s)
            if do_noise:
                frame_orig = np.clip(
                    base_img.astype(np.float32) + rng.normal(0.0, noise_sigma, size=base_img.shape).astype(np.float32),
                    0, 255,
                ).astype(np.uint8)
            else:
                frame_orig = base_img

            rec, blur_box_src = _infer_frame_and_record(
                pipe, frame_orig, ts,
                simule=True, segment_id=seg["segment"],
                resp_buffer_rgb=None, resp_fps=4.0,
                run_respiration=False, static_images_mode=True,
            )
            records.append(rec)

            # Generer 15 frames pour cette seconde (transition simple sans effet ; bruit leger par frame si fixe)
            for sub_f in range(int(EXPORT_FPS)):
                if sub_f == 0:
                    f_src = frame_orig
                elif do_noise:
                    f_src = np.clip(
                        base_img.astype(np.float32) + rng.normal(0.0, noise_sigma, size=base_img.shape).astype(np.float32),
                        0, 255,
                    ).astype(np.uint8)
                else:
                    f_src = base_img
                canvas, lb = letterbox_frame_rgb(f_src, EXPORT_W, EXPORT_H)
                if not no_blur:
                    raw_box_dst = _map_box_to_letterbox(blur_box_src, lb)
                    box_dst, box_src_kind = resolve_blur_box_with_fallback(
                        raw_box_dst, last_known_box_dst, EXPORT_W, EXPORT_H
                    )
                    if box_src_kind == "detected":
                        last_known_box_dst = list(box_dst)
                    canvas, bstat = apply_face_blur_and_measure(canvas, box_dst)
                    if bstat is not None:
                        bstat["box_source"] = box_src_kind
                        blur_stats.append(bstat)
                out_frames.append(canvas)

        cur_sec += seg_dur

    raw_events = evaluate_alerts(records, config_path=DEFAULT_ALERTS_CONFIG)
    events_with_delays, injected_summary = attach_event_delays(raw_events, injected_raw)

    out_dir.mkdir(parents=True, exist_ok=True)
    vid_name = "demo_NON_FLOUTE.mp4" if no_blur else "demo.mp4"
    video_path = out_dir / vid_name
    journal_path = out_dir / "journal.json"

    write_h264_mp4(out_frames, video_path, fps=EXPORT_FPS)
    blur_check_meta = summarize_blur_measurements(None if no_blur else blur_stats)

    journal = {
        "meta": {
            "scenario_id": "scenario_2_evenements_simules",
            "scenario_title": "Scénario 2 — Événements simulés (synthétique, jeux publics)",
            "render_mode": "rendu hors ligne",
            "duration_sec": float(cur_sec),
            "fps": float(EXPORT_FPS),
            "resolution": [EXPORT_W, EXPORT_H],
            "blurred_video": not no_blur,
            "blur_check": blur_check_meta,
            "preview_only": preview_sec is not None,
            "alerts_config_sha256": alerts_sha,
            "respiration_config_sha256": resp_sha,
            "latency_dev_machine_ms": copied_lat,
            "limits_notice": [
                "Tout ce scénario est SYNTHÉTIQUE (images fixes + bruit léger ; démontre l'intégration, pas la qualité réelle).",
                "Les occlusions synthétiques « visage couvert » utilisent le même procédé que la calibration : résultat circulaire.",
                "Le segment seg_c_visage_couvert_manque (youtube-38.png) est conservé volontairement comme limite connue.",
                "Respiration indisponible (images fixes). Classe « côté » absente. Aucun modèle d'expressions faciales.",
                "Prototype académique, pas un dispositif médical, aucune interprétation clinique.",
            ],
        },
        "records": records,
        "events": events_with_delays,
        "injected_events": injected_summary,
    }
    journal_path.write_text(json.dumps(journal, indent=2, ensure_ascii=False), encoding="utf-8")

    check = verify_demo_outputs(
        video_path, journal_path,
        expected_simule=True,
        blur_measurements=None if no_blur else blur_stats,
    )
    return check


def main() -> None:
    ap = argparse.ArgumentParser(description="Exporte les fichiers de demonstration locaux dans data/demo/.")
    ap.add_argument("--preview-sec", type=float, default=None, help="Limiter chaque scenario a N secondes (ex: 10).")
    ap.add_argument("--no-blur", action="store_true", help="Produire *_NON_FLOUTE.mp4 (desactive par defaut).")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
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
    _, alerts_sha = load_alerts_v0_config(DEFAULT_ALERTS_CONFIG)
    _, resp_sha = load_respiration_v1_config(DEFAULT_RESPIRATION_CONFIG)
    copied_lat = _load_copied_dev_latencies()

    s1_check = export_scenario_1(
        pipe, ROOT / "data/demo/scenario_1", args.preview_sec, args.no_blur, copied_lat, alerts_sha, resp_sha
    )
    s2_check = export_scenario_2(
        pipe, ROOT / "data/demo/scenario_2", args.preview_sec, args.no_blur, copied_lat, alerts_sha, resp_sha
    )

    summary = {
        "preview_sec": args.preview_sec,
        "blurred_default": not args.no_blur,
        "scenario_1": s1_check,
        "scenario_2": s2_check,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if not (s1_check["ok"] and s2_check["ok"]):
        sys.exit(1)


if __name__ == "__main__":
    main()
