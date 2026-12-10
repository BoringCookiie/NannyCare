"""Fonctions pures et utilitaires d'export des fichiers de demonstration (v0).

Principes :
- Aucun modele, aucun seuil, aucune regle d'alerte n'est modifie.
- L'inference s'effectue toujours sur les frames ORIGINALES non floutees ; le flou visage
  est applique uniquement lors de l'encodage video H.264 (960x540, 15 fps, sans audio).
- Toutes les coordonnees (17 points pose, 68 points visage) sont normalisees dans [0, 1]
  par rapport au cadre exact de la video exportee (letterbox pris en compte).
- Fonctions pures facilement testables unitairement (selection, normalisation, delais, flou).
"""
from __future__ import annotations

import copy
import hashlib
import json
import tempfile
from fractions import Fraction
from pathlib import Path
from typing import Any, Mapping, Sequence

import av
import cv2
import numpy as np

from nannycare.alerts_v0 import DEFAULT_ALERTS_CONFIG, evaluate_alerts
from nannycare.models.face_infanface import estimate_face_box_from_pose


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def select_calm_air_clip(
    candidates: Sequence[Mapping[str, Any]],
    min_dur_sec: float = 45.0,
    max_dur_sec: float = 62.0,
) -> dict[str, Any] | None:
    """Selection deterministe du Scenario 1 (Nuit calme, vrai clip).

    Regle :
    - zero alerte (`n_alerts == 0`) ;
    - duree comprise dans `[min_dur_sec, max_dur_sec]` (clips AIR 45 a 60 s, tolerance ~61 s bruts) ;
    - maximise `n_valid_resp` (nb de fenetres respiratoires valides) ;
    - ex aequo : ordre alphabetique du chemin (`path`).
    Retourne `None` si aucun candidat ne remplit la regle.
    """
    eligible = [
        dict(c) for c in candidates
        if int(c.get("n_alerts", 0)) == 0
        and float(min_dur_sec) <= float(c.get("dur_sec", 0.0)) <= float(max_dur_sec)
    ]
    if not eligible:
        return None
    eligible.sort(key=lambda c: (-int(c.get("n_valid_resp", 0)), str(c.get("path", ""))))
    return eligible[0]


def compute_letterbox_params(
    src_w: int,
    src_h: int,
    dst_w: int = 960,
    dst_h: int = 540,
) -> dict[str, float | int]:
    """Calcule l'echelle et les marges de letterbox pour ajuster (src_w, src_h) dans (dst_w, dst_h)."""
    if src_w <= 0 or src_h <= 0 or dst_w <= 0 or dst_h <= 0:
        raise ValueError("Dimensions invalides pour letterbox")
    scale = min(float(dst_w) / float(src_w), float(dst_h) / float(src_h))
    new_w = max(1, int(round(src_w * scale)))
    new_h = max(1, int(round(src_h * scale)))
    pad_x = (dst_w - new_w) // 2
    pad_y = (dst_h - new_h) // 2
    return {
        "scale": float(scale),
        "new_w": int(new_w),
        "new_h": int(new_h),
        "pad_x": int(pad_x),
        "pad_y": int(pad_y),
        "src_w": int(src_w),
        "src_h": int(src_h),
        "dst_w": int(dst_w),
        "dst_h": int(dst_h),
    }


def letterbox_frame_rgb(
    frame_rgb: np.ndarray,
    dst_w: int = 960,
    dst_h: int = 540,
) -> tuple[np.ndarray, dict[str, float | int]]:
    """Redimensionne avec conservation du ratio (letterbox noir) dans (dst_h, dst_w, 3)."""
    h, w = frame_rgb.shape[:2]
    lb = compute_letterbox_params(w, h, dst_w=dst_w, dst_h=dst_h)
    interp = cv2.INTER_AREA if lb["scale"] < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(frame_rgb, (int(lb["new_w"]), int(lb["new_h"])), interpolation=interp)
    canvas = np.zeros((dst_h, dst_w, 3), dtype=np.uint8)
    py, px = int(lb["pad_y"]), int(lb["pad_x"])
    canvas[py:py + int(lb["new_h"]), px:px + int(lb["new_w"])] = resized
    return canvas, lb


def normalize_pose_keypoints(
    kpts_17_xy: Sequence[Sequence[float]] | np.ndarray,
    scores_17: Sequence[float] | np.ndarray,
    src_w: int,
    src_h: int,
    dst_w: int = 960,
    dst_h: int = 540,
    valid: bool = True,
) -> list[list[float]]:
    """Normalise 17 keypoints pose en `[x_norm, y_norm, score]` dans `[0, 1]` par rapport a la video exportee."""
    if not valid:
        return [[0.0, 0.0, 0.0] for _ in range(17)]
    lb = compute_letterbox_params(src_w, src_h, dst_w=dst_w, dst_h=dst_h)
    scale = float(lb["scale"])
    px, py = float(lb["pad_x"]), float(lb["pad_y"])
    out: list[list[float]] = []
    for i in range(17):
        x, y = float(kpts_17_xy[i][0]), float(kpts_17_xy[i][1])
        sc = float(scores_17[i])
        xn = float(np.clip((x * scale + px) / float(dst_w), 0.0, 1.0))
        yn = float(np.clip((y * scale + py) / float(dst_h), 0.0, 1.0))
        sc_c = float(np.clip(sc, 0.0, 1.0))
        out.append([round(xn, 5), round(yn, 5), round(sc_c, 4)])
    return out


def normalize_face_landmarks(
    pts_68_xy: Sequence[Sequence[float]] | np.ndarray,
    src_w: int,
    src_h: int,
    dst_w: int = 960,
    dst_h: int = 540,
    valid: bool = True,
) -> list[list[float]]:
    """Normalise 68 reperes visage en `[x_norm, y_norm]` dans `[0, 1]` par rapport a la video exportee."""
    if not valid:
        return [[0.0, 0.0] for _ in range(68)]
    lb = compute_letterbox_params(src_w, src_h, dst_w=dst_w, dst_h=dst_h)
    scale = float(lb["scale"])
    px, py = float(lb["pad_x"]), float(lb["pad_y"])
    out: list[list[float]] = []
    for i in range(68):
        x, y = float(pts_68_xy[i][0]), float(pts_68_xy[i][1])
        xn = float(np.clip((x * scale + px) / float(dst_w), 0.0, 1.0))
        yn = float(np.clip((y * scale + py) / float(dst_h), 0.0, 1.0))
        out.append([round(xn, 5), round(yn, 5)])
    return out


def compute_face_blur_box(
    img_w: int,
    img_h: int,
    face_pts_68: np.ndarray | None = None,
    face_valid: bool = False,
    pose_kpts_17: np.ndarray | None = None,
    pose_scores_17: np.ndarray | None = None,
    pose_valid: bool = False,
    margin_ratio: float = 0.35,
) -> list[int] | None:
    """Calcule la zone visage `[x1, y1, x2, y2]` a flouter (repere 68 si valide, sinon boite tete pose, avec marge)."""
    if face_valid and face_pts_68 is not None and len(face_pts_68) == 68:
        pts = np.asarray(face_pts_68, dtype=np.float32)
        if np.isfinite(pts).all():
            x0, y0 = float(np.min(pts[:, 0])), float(np.min(pts[:, 1]))
            x1, y1 = float(np.max(pts[:, 0])), float(np.max(pts[:, 1]))
            bw, bh = max(x1 - x0, 24.0), max(y1 - y0, 24.0)
            mx, my = margin_ratio * bw, margin_ratio * bh
            rx0 = max(0, int(np.floor(x0 - mx)))
            ry0 = max(0, int(np.floor(y0 - my)))
            rx1 = min(img_w, int(np.ceil(x1 + mx)))
            ry1 = min(img_h, int(np.ceil(y1 + my)))
            if rx1 - rx0 >= 16 and ry1 - ry0 >= 16:
                return [rx0, ry0, rx1, ry1]

    if pose_valid and pose_kpts_17 is not None and pose_scores_17 is not None:
        fbox = estimate_face_box_from_pose(pose_kpts_17, pose_scores_17, img_w, img_h)
        if fbox is not None:
            bx, by, bw, bh = fbox
            mx, my = 0.25 * bw, 0.25 * bh
            rx0 = max(0, int(np.floor(bx - mx)))
            ry0 = max(0, int(np.floor(by - my)))
            rx1 = min(img_w, int(np.ceil(bx + bw + mx)))
            ry1 = min(img_h, int(np.ceil(by + bh + my)))
            if rx1 - rx0 >= 16 and ry1 - ry0 >= 16:
                return [rx0, ry0, rx1, ry1]
    return None


def resolve_blur_box_with_fallback(
    box_dst: Sequence[int] | None,
    last_known_box: Sequence[int] | None,
    img_w: int,
    img_h: int,
    enlarge_ratio: float = 0.25,
    central_frac: float = 0.60,
) -> tuple[list[int], str]:
    """Resout la zone a flouter sans jamais laisser une frame nette.

    Ordre de priorite :
    1. `box_dst` issue des reperes 68 ou de la boite tete pose (`"detected"`) ;
    2. sinon derniere boite connue elargie de `enlarge_ratio` par cote (`"fallback_last_box"`) ;
    3. sinon zone centrale (`central_frac` de l'image, `"fallback_central"`).
    """
    if box_dst is not None:
        x0 = max(0, int(box_dst[0]))
        y0 = max(0, int(box_dst[1]))
        x1 = min(img_w, int(box_dst[2]))
        y1 = min(img_h, int(box_dst[3]))
        if x1 - x0 >= 16 and y1 - y0 >= 16:
            return [x0, y0, x1, y1], "detected"

    if last_known_box is not None:
        lx0, ly0, lx1, ly1 = [int(v) for v in last_known_box[:4]]
        bw = max(lx1 - lx0, 24)
        bh = max(ly1 - ly0, 24)
        mx = int(np.ceil(enlarge_ratio * bw))
        my = int(np.ceil(enlarge_ratio * bh))
        x0 = max(0, lx0 - mx)
        y0 = max(0, ly0 - my)
        x1 = min(img_w, lx1 + mx)
        y1 = min(img_h, ly1 + my)
        if x1 - x0 >= 16 and y1 - y0 >= 16:
            return [x0, y0, x1, y1], "fallback_last_box"

    cw = max(16, int(round(img_w * central_frac)))
    ch = max(16, int(round(img_h * central_frac)))
    x0 = max(0, (img_w - cw) // 2)
    y0 = max(0, (img_h - ch) // 2)
    x1 = min(img_w, x0 + cw)
    y1 = min(img_h, y0 + ch)
    return [x0, y0, x1, y1], "fallback_central"


def summarize_blur_measurements(
    blur_measurements: Sequence[Mapping[str, Any]] | None,
) -> dict[str, Any]:
    """Agrege les statistiques de floutage visage (repli et chute de variance du Laplacien)."""
    if not blur_measurements:
        return {
            "n_frames_total": 0,
            "n_frames_detected_box": 0,
            "fallback_frames": 0,
            "fallback_last_box_frames": 0,
            "fallback_central_frames": 0,
            "fallback_non_black_frames": 0,
            "n_frames_laplacian_measured": 0,
            "min_laplacian_drop_pct": None,
            "mean_laplacian_drop_pct": None,
            "below_80pct_count": 0,
        }

    valid_items = [b for b in blur_measurements if b is not None]
    n_total = len(valid_items)
    n_det = sum(1 for b in valid_items if b.get("box_source", "detected") == "detected")
    n_fb_last = sum(1 for b in valid_items if b.get("box_source") == "fallback_last_box")
    n_fb_cent = sum(1 for b in valid_items if b.get("box_source") == "fallback_central")
    n_fb_non_black = sum(
        1 for b in valid_items
        if b.get("box_source") in ("fallback_last_box", "fallback_central")
        and float(b.get("lap_before", 0.0)) > 1.0
    )
    drops = [float(b["drop_pct"]) for b in valid_items if float(b.get("lap_before", 0.0)) > 1.0]
    below = sum(1 for d in drops if d < 80.0)
    return {
        "n_frames_total": int(n_total),
        "n_frames_detected_box": int(n_det),
        "fallback_frames": int(n_fb_last + n_fb_cent),
        "fallback_last_box_frames": int(n_fb_last),
        "fallback_central_frames": int(n_fb_cent),
        "fallback_non_black_frames": int(n_fb_non_black),
        "n_frames_laplacian_measured": int(len(drops)),
        "min_laplacian_drop_pct": round(float(np.min(drops)), 2) if drops else None,
        "mean_laplacian_drop_pct": round(float(np.mean(drops)), 2) if drops else None,
        "below_80pct_count": int(below),
    }


def apply_face_blur_and_measure(
    frame_rgb: np.ndarray,
    blur_box: Sequence[int] | None,
) -> tuple[np.ndarray, dict[str, float] | None]:
    """Applique un flou gaussien fort dans `blur_box` et mesure la baisse de variance du Laplacien."""
    if blur_box is None:
        return frame_rgb.copy(), None
    x0, y0, x1, y1 = [int(v) for v in blur_box[:4]]
    h, w = frame_rgb.shape[:2]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, x1), min(h, y1)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return frame_rgb.copy(), None

    out = frame_rgb.copy()
    roi_before = out[y0:y1, x0:x1]
    gray_b = cv2.cvtColor(roi_before, cv2.COLOR_RGB2GRAY)
    lap_before = float(cv2.Laplacian(gray_b, cv2.CV_64F).var())

    # Noyau impair fort (au moins 41 px, proportionnel a la boite) + 2 passes pour garantir baisse >= 80 %
    k = max(41, int(0.65 * min(x1 - x0, y1 - y0)))
    if k % 2 == 0:
        k += 1
    k = min(k, 151)
    blurred = cv2.GaussianBlur(roi_before, (k, k), sigmaX=max(12.0, k / 3.0))
    blurred = cv2.GaussianBlur(blurred, (k, k), sigmaX=max(12.0, k / 3.0))
    out[y0:y1, x0:x1] = blurred

    gray_a = cv2.cvtColor(blurred, cv2.COLOR_RGB2GRAY)
    lap_after = float(cv2.Laplacian(gray_a, cv2.CV_64F).var())
    drop_pct = (100.0 * (1.0 - lap_after / lap_before)) if lap_before > 1e-6 else 100.0

    return out, {
        "lap_before": round(lap_before, 3),
        "lap_after": round(lap_after, 3),
        "drop_pct": round(drop_pct, 2),
    }


def attach_event_delays(
    events: Sequence[Mapping[str, Any]],
    injected_events: Sequence[Mapping[str, Any]],
    tolerance_after_end_sec: float = 2.0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Fonction pure : calcule le delai reel (debut de condition -> alerte) pour le Scenario 2.

    Retourne `(events_with_delays, injected_events_summary)` sans muter les entrees.
    """
    evs_out = [copy.deepcopy(dict(e)) for e in events]
    for ev in evs_out:
        ev["delai_depuis_injection_sec"] = None

    inj_out: list[dict[str, Any]] = []
    for inj in injected_events:
        s0 = float(inj["start_sec"])
        s1 = float(inj["end_sec"])
        cause = str(inj["cause"])
        matched = []
        for ev in evs_out:
            t = float(ev["timestamp"])
            if (s0 - 1e-6) <= t <= (s1 + tolerance_after_end_sec) and cause in (ev.get("causes") or []):
                delay = round(t - s0, 3)
                ev["delai_depuis_injection_sec"] = delay
                matched.append((ev, delay))

        if matched:
            first_delay = min(d for _, d in matched)
            urg_delays = [d for ev, d in matched if ev.get("niveau") == "URGENT"]
            urgent_delay = min(urg_delays) if urg_delays else None
            detected = True
        else:
            first_delay = None
            urgent_delay = None
            detected = False

        inj_out.append({
            "segment": str(inj["segment"]),
            "cause": cause,
            "start_sec": round(s0, 3),
            "end_sec": round(s1, 3),
            "expected_levels": list(inj.get("expected_levels", [])),
            "detected": detected,
            "missed": not detected,
            "delay_first_alert_sec": first_delay,
            "delay_urgent_sec": urgent_delay,
        })

    return evs_out, inj_out


def write_h264_mp4(
    frames_rgb: Sequence[np.ndarray],
    out_path: Path,
    fps: float = 15.0,
) -> None:
    """Encode une sequence de frames RGB en MP4 H.264 (libx264, yuv420p, sans audio) via dossier temporaire."""
    if not frames_rgb:
        raise ValueError("Aucune frame a encoder")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames_rgb[0].shape[:2]

    with tempfile.TemporaryDirectory(prefix="nannycare_demo_") as tmpdir:
        tmp_mp4 = Path(tmpdir) / out_path.name
        rate = Fraction(fps).limit_denominator(1000)
        container = av.open(str(tmp_mp4), mode="w")
        try:
            stream = container.add_stream("libx264", rate=rate)
            stream.width = int(w)
            stream.height = int(h)
            stream.pix_fmt = "yuv420p"
            stream.options = {"crf": "23", "preset": "medium", "movflags": "+faststart"}
            for i, fr in enumerate(frames_rgb):
                vf = av.VideoFrame.from_ndarray(np.ascontiguousarray(fr), format="rgb24")
                vf.pts = i
                for packet in stream.encode(vf):
                    container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)
        finally:
            container.close()
        out_path.write_bytes(tmp_mp4.read_bytes())


def verify_demo_outputs(
    video_path: Path,
    journal_path: Path,
    expected_simule: bool,
    blur_measurements: Sequence[Mapping[str, float]] | None = None,
    alerts_cfg_path: Path = DEFAULT_ALERTS_CONFIG,
) -> dict[str, Any]:
    """Verifications automatiques completes sur la video exportee, le journal JSON et le flou."""
    errors: list[str] = []
    warnings: list[str] = []

    # 1. Verification video via PyAV
    size_bytes = video_path.stat().st_size
    size_mb = size_bytes / (1024.0 * 1024.0)
    c = av.open(str(video_path))
    try:
        v_streams = [s for s in c.streams if s.type == "video"]
        a_streams = [s for s in c.streams if s.type == "audio"]
        if len(v_streams) != 1:
            errors.append(f"Attendu 1 flux video, recu {len(v_streams)}")
        if len(a_streams) != 0:
            errors.append(f"Attendu 0 piste audio, recu {len(a_streams)}")
        vs = v_streams[0]
        w, h = int(vs.codec_context.width), int(vs.codec_context.height)
        fps_v = float(vs.average_rate or vs.guessed_rate)
        codec_name = str(vs.codec_context.name)
        n_frames = sum(1 for _ in c.decode(video=0))
        dur_v = n_frames / max(fps_v, 1e-6)
    finally:
        c.close()

    if (w, h) != (960, 540):
        errors.append(f"Resolution attendue 960x540, recue {w}x{h}")
    if abs(fps_v - 15.0) > 0.1:
        errors.append(f"FPS attendu 15.0, recu {fps_v}")
    if codec_name != "h264":
        errors.append(f"Codec attendu h264, recu {codec_name}")
    if size_mb >= 25.0:
        errors.append(f"Taille video >= 25 Mo ({size_mb:.2f} Mo)")

    # 2. Verification journal JSON
    j = json.loads(journal_path.read_text(encoding="utf-8"))
    recs = j.get("records", [])
    evs = j.get("events", [])
    expected_n_sec = int(round(dur_v))
    if abs(len(recs) - expected_n_sec) > 1:
        errors.append(f"Nb records 1 Hz ({len(recs)}) incoherent avec duree video ({dur_v:.2f} s)")

    for idx, r in enumerate(recs):
        if bool(r.get("simule")) is not expected_simule:
            errors.append(f"Record {idx}: simule={r.get('simule')} != {expected_simule}")
            break
        if not isinstance(r.get("pose_valid"), bool):
            errors.append(f"Record {idx}: champ pose_valid manquant ou non booleen")
            break
        if r.get("pose_valid") is not bool((r.get("pose") or {}).get("valid")):
            errors.append(f"Record {idx}: pose_valid incoherent avec pose.valid")
            break
        pk = (r.get("pose") or {}).get("keypoints_17", [])
        if len(pk) != 17:
            errors.append(f"Record {idx}: pose.keypoints_17 a {len(pk)} points (!= 17)")
            break
        for pt in pk:
            if not (0.0 <= float(pt[0]) <= 1.0 and 0.0 <= float(pt[1]) <= 1.0):
                errors.append(f"Record {idx}: pose coord hors [0,1] : {pt}")
                break
        fk = (r.get("visage") or {}).get("reperes_68", [])
        if len(fk) != 68:
            errors.append(f"Record {idx}: visage.reperes_68 a {len(fk)} points (!= 68)")
            break
        for pt in fk:
            if not (0.0 <= float(pt[0]) <= 1.0 and 0.0 <= float(pt[1]) <= 1.0):
                errors.append(f"Record {idx}: visage coord hors [0,1] : {pt}")
                break

    # Recalcul alerts_v0 sur records et comparaison stricte (hors champ delai_depuis_injection_sec)
    recalc = evaluate_alerts(recs, config_path=alerts_cfg_path)
    stripped_evs = [{k: v for k, v in e.items() if k != "delai_depuis_injection_sec"} for e in evs]
    if stripped_evs != recalc:
        errors.append(f"events du journal ({len(stripped_evs)}) != recalcul alerts_v0 ({len(recalc)})")

    if expected_simule:
        for e in evs:
            if "delai_depuis_injection_sec" not in e:
                errors.append("Champ delai_depuis_injection_sec manquant dans un evenement du Scenario 2")
                break

    # 3. Verification flou visage (baisse variance Laplacien >= 80 %) et coherence meta.blur_check
    blur_summary = summarize_blur_measurements(blur_measurements)
    if blur_summary["below_80pct_count"] > 0:
        warnings.append(
            f"Flou visage < 80 % de baisse du Laplacien sur "
            f"{blur_summary['below_80pct_count']}/{blur_summary['n_frames_laplacian_measured']} frames "
            f"(min={blur_summary['min_laplacian_drop_pct']} %)"
        )
    meta = j.get("meta") or {}
    if meta.get("blurred_video") is True and "blur_check" not in meta:
        errors.append("Champ meta.blur_check manquant dans le journal")
    if not expected_simule and not meta.get("selection_note"):
        errors.append("Champ meta.selection_note manquant dans le journal du Scenario 1")

    n_recs = len(recs)
    pose_valid_count = sum(1 for r in recs if r.get("pose_valid") is True)
    posture_valid_count = sum(1 for r in recs if (r.get("posture") or {}).get("valid") is True)
    visage_valid_count = sum(1 for r in recs if (r.get("visage") or {}).get("valid") is True)

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "video_check": {
            "path": str(video_path),
            "codec": codec_name,
            "resolution": [w, h],
            "fps": round(fps_v, 3),
            "n_frames": int(n_frames),
            "duration_sec": round(dur_v, 3),
            "audio_streams": len(a_streams),
            "size_mb": round(size_mb, 3),
        },
        "journal_check": {
            "path": str(journal_path),
            "n_records": n_recs,
            "n_events": len(evs),
            "events_match_recalc": stripped_evs == recalc,
            "simule_flag_expected": expected_simule,
            "pose_valid_count": pose_valid_count,
            "pose_valid_pct": round(100.0 * pose_valid_count / max(n_recs, 1), 2),
            "posture_valid_count": posture_valid_count,
            "posture_valid_pct": round(100.0 * posture_valid_count / max(n_recs, 1), 2),
            "visage_valid_count": visage_valid_count,
            "visage_valid_pct": round(100.0 * visage_valid_count / max(n_recs, 1), 2),
        },
        "blur_check": blur_summary,
    }
