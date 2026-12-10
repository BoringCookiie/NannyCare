"""Fonctions pures et utilitaires pour la demonstration 5 minutes NANNYCARE (Phases 3-4).

Regles strictes :
- Aucun modele, seuil ou regle d'alerte modifie.
- Inference sur les frames ORIGINALES (apres injection eventuelle d'un patch nez+bouche
  ou d'une image fixe, AVANT tout floutage).
- Floutage visage applique uniquement a l'export video (repli obligatoire si boite absente).
- Aucune donnee emotionnelle : les deux indicateurs geometriques faciaux (ouverture bouche/yeux)
  sont purement experimentaux et etiquetes non valides sur nourrissons.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import av
import cv2
import numpy as np
import yaml

from nannycare.alerts_v0 import DEFAULT_ALERTS_CONFIG, evaluate_alerts
from nannycare.config import PROJECT_ROOT
from nannycare.demo_export_v0 import compute_letterbox_params, summarize_blur_measurements
from nannycare.models.spectral_flow import extract_flow_pca_and_oob
from nannycare.signal_utils import bandpass

DEFAULT_DEMO5MIN_CONFIG = PROJECT_ROOT / "configs" / "demo5min.yaml"


def load_demo5min_config(config_path: str | Path = DEFAULT_DEMO5MIN_CONFIG) -> tuple[dict[str, Any], str]:
    p = Path(config_path)
    raw = p.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    cfg = yaml.safe_load(raw.decode("utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError(f"Configuration demo5min invalide : {p}")
    return cfg, sha


def validate_no_injection_overlaps_cut(
    chapters: Sequence[Mapping[str, Any]],
    cuts_sec: Sequence[float],
) -> list[str]:
    """Verifie qu'aucun chapitre injecte (`simule=True`) ne chevauche une coupure AIR."""
    errors: list[str] = []
    for ch in chapters:
        if not bool(ch.get("simule", False)):
            continue
        s0 = float(ch["start_sec"])
        s1 = float(ch["end_sec"])
        for c in cuts_sec:
            cf = float(c)
            if s0 - 1e-6 < cf < s1 + 1e-6:
                errors.append(
                    f"Injection '{ch.get('id')}' [{s0}, {s1}] chevauche la coupure AIR a {cf} s"
                )
    return errors


def chapter_at_time(chapters: Sequence[Mapping[str, Any]], t_sec: float) -> Mapping[str, Any]:
    """Retourne le chapitre actif a l'instant `t_sec`."""
    for ch in chapters:
        if float(ch["start_sec"]) - 1e-9 <= t_sec < float(ch["end_sec"]) - 1e-9:
            return ch
    return chapters[-1]


def compute_experimental_face_ratios(
    pts_68: Sequence[Sequence[float]] | np.ndarray | None,
    valid: bool,
) -> tuple[float | None, float | None]:
    """Indicateurs geometriques experimentaux (non valides sur nourrissons, pas une analyse d'expressions).

    Retourne `(mouth_open_ratio_exp, eye_open_ratio_exp)` a partir des 68 reperes (convention iBUG/300-W) :
    - Bouche : ratio hauteur interieure (61-67, 62-66, 63-65) / largeur (48-54)
    - Yeux : moyenne EAR oeil gauche (36..41) et droit (42..47)
    """
    if not valid or pts_68 is None:
        return None, None
    pts = np.asarray(pts_68, dtype=np.float64)
    if pts.shape != (68, 2) or not np.isfinite(pts).all():
        return None, None

    def _dist(a: int, b: int) -> float:
        return float(np.linalg.norm(pts[a] - pts[b]))

    mouth_w = _dist(48, 54)
    mouth_ratio: float | None = None
    if mouth_w > 1e-4:
        mouth_h = (_dist(61, 67) + _dist(62, 66) + _dist(63, 65)) / 3.0
        mouth_ratio = round(float(np.clip(mouth_h / mouth_w, 0.0, 2.0)), 4)

    le_w = _dist(36, 39)
    re_w = _dist(42, 45)
    ear_vals: list[float] = []
    if le_w > 1e-4:
        ear_vals.append((_dist(37, 41) + _dist(38, 40)) / (2.0 * le_w))
    if re_w > 1e-4:
        ear_vals.append((_dist(43, 47) + _dist(44, 46)) / (2.0 * re_w))
    eye_ratio = round(float(np.clip(np.mean(ear_vals), 0.0, 1.5)), 4) if ear_vals else None
    return mouth_ratio, eye_ratio


def apply_pose_based_covered_face_patch(
    frame_rgb: np.ndarray,
    head_box_xywh: Sequence[float] | None,
    rng: np.random.Generator,
) -> tuple[np.ndarray, list[int] | None]:
    """Applique un patch opaque synthetique sur la zone nez+bouche d'apres la boite tete de la pose.

    Applique sur la frame ORIGINALE AVANT l'inference (les modeles tournent sur la scene modifiee).
    Resultat circulaire avec la calibration de la regle « visage couvert ».
    """
    out = frame_rgb.copy()
    if head_box_xywh is None:
        return out, None
    h, w = out.shape[:2]
    bx, by, bw, bh = [float(v) for v in head_box_xywh[:4]]
    if bw < 16 or bh < 16:
        return out, None

    # Zone nez+bouche dans la partie centrale-basse de la boite tete issue de la pose
    x0 = max(0, int(round(bx + 0.14 * bw)))
    x1 = min(w, int(round(bx + 0.86 * bw)))
    y0 = max(0, int(round(by + 0.40 * bh)))
    y1 = min(h, int(round(by + 0.94 * bh)))
    if x1 - x0 < 12 or y1 - y0 < 12:
        return out, None

    # Tissu sombre opaque legerement texture (meme esprit que dark_cloth)
    patch = np.clip(
        rng.normal(loc=26.0, scale=5.0, size=(y1 - y0, x1 - x0, 3)),
        0,
        255,
    ).astype(np.uint8)
    out[y0:y1, x0:x1] = patch
    return out, [x0, y0, x1, y1]


def draw_watermark_and_cut_marker(
    canvas_rgb: np.ndarray,
    is_simule: bool,
    is_cut_banner: bool,
    cut_label: str = "COUPURE AIR",
) -> np.ndarray:
    """Incruste uniquement le filigrane SIMULE (segments injectes) et le marqueur de coupure.

    Ne dessine ni squelette, ni reperes, ni chiffres (geres par l'interface web).
    """
    if not is_simule and not is_cut_banner:
        return canvas_rgb
    out = canvas_rgb.copy()
    h, w = out.shape[:2]

    if is_simule:
        # Filigrane sobre et lisible en haut a droite (marge 36 px pour ne jamais rogner le bord)
        text = "SIMULE"
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.85
        thick = 2
        (tw, th), _ = cv2.getTextSize(text, font, scale, thick)
        pad_x, pad_y = 14, 10
        x1 = w - 36
        x0 = max(0, x1 - tw - 2 * pad_x)
        y0 = 18
        y1 = y0 + th + 2 * pad_y
        overlay = out.copy()
        cv2.rectangle(overlay, (x0, y0), (x1, y1), (190, 45, 75), -1)
        cv2.addWeighted(overlay, 0.78, out, 0.22, 0, out)
        cv2.rectangle(out, (x0, y0), (x1, y1), (255, 220, 230), 2)
        cv2.putText(out, text, (x0 + pad_x, y1 - pad_y - 2), font, scale, (255, 255, 255), thick, cv2.LINE_AA)

    if is_cut_banner:
        text = cut_label
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.75
        thick = 2
        (tw, th), _ = cv2.getTextSize(text, font, scale, thick)
        pad_x, pad_y = 12, 8
        x0, y0 = 20, 18
        x1, y1 = min(w, x0 + tw + 2 * pad_x), y0 + th + 2 * pad_y
        overlay = out.copy()
        cv2.rectangle(overlay, (x0, y0), (x1, y1), (28, 34, 58), -1)
        cv2.addWeighted(overlay, 0.82, out, 0.18, 0, out)
        cv2.rectangle(out, (x0, y0), (x1, y1), (255, 196, 70), 2)
        cv2.putText(out, text, (x0 + pad_x, y1 - pad_y - 2), font, scale, (255, 225, 130), thick, cv2.LINE_AA)

    return out


def annotate_demo5min_events(
    events: Sequence[Mapping[str, Any]],
    injected_events: Sequence[Mapping[str, Any]],
    tolerance_after_end_sec: float = 2.0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Fonction pure : relie les evenements alerts_v0 aux injections et calcule les delais reels.

    - Les evenements lies a une injection portent `delai_depuis_injection_sec`, `linked_injection_segment`
      et `non_injectee = False`.
    - Les evenements sans lien avec une injection portent `non_injectee = True` et `delai_depuis_injection_sec = None`.
    """
    evs_out = [copy.deepcopy(dict(e)) for e in events]
    for ev in evs_out:
        ev["delai_depuis_injection_sec"] = None
        ev["linked_injection_segment"] = None
        ev["non_injectee"] = True

    inj_out: list[dict[str, Any]] = []
    for inj in injected_events:
        s0 = float(inj["start_sec"])
        s1 = float(inj["end_sec"])
        cause = inj.get("cause")
        seg_id = str(inj["segment"])
        matched: list[tuple[dict[str, Any], float]] = []

        if cause:
            for ev in evs_out:
                t = float(ev["timestamp"])
                if (s0 - 1e-6) <= t <= (s1 + tolerance_after_end_sec) and str(cause) in (ev.get("causes") or []):
                    delay = round(t - s0, 3)
                    ev["delai_depuis_injection_sec"] = delay
                    ev["linked_injection_segment"] = seg_id
                    ev["non_injectee"] = False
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
            "segment": seg_id,
            "cause": cause,
            "start_sec": round(s0, 3),
            "end_sec": round(s1, 3),
            "expected_levels": list(inj.get("expected_levels", [])),
            "detected": detected if cause else None,
            "missed": (not detected) if cause else False,
            "delay_first_alert_sec": first_delay,
            "delay_urgent_sec": urgent_delay,
        })

    return evs_out, inj_out


def compute_video_content_rect(
    stage_w: float,
    stage_h: float,
    video_w: float,
    video_h: float,
) -> dict[str, float]:
    """Calcule la zone exacte du contenu video (hors bandes noires `object-fit: contain`)."""
    if stage_w <= 0 or stage_h <= 0 or video_w <= 0 or video_h <= 0:
        return {"offset_x": 0.0, "offset_y": 0.0, "draw_w": float(max(stage_w, 0.0)), "draw_h": float(max(stage_h, 0.0))}
    scale = min(float(stage_w) / float(video_w), float(stage_h) / float(video_h))
    draw_w = float(video_w) * scale
    draw_h = float(video_h) * scale
    offset_x = (float(stage_w) - draw_w) * 0.5
    offset_y = (float(stage_h) - draw_h) * 0.5
    return {"offset_x": offset_x, "offset_y": offset_y, "draw_w": draw_w, "draw_h": draw_h}


def interpolate_pose_5hz_safe(
    pose_5hz: Sequence[Mapping[str, Any]],
    t_sec: float,
    cuts_sec: Sequence[float] = (),
    chapters: Sequence[Mapping[str, Any]] = (),
    max_jump_frac_w: float = 0.15,
    video_aspect_h_over_w: float = 720.0 / 1280.0,
) -> dict[str, Any] | None:
    """Interpolation securisee de pose_5hz (miroir exact de app.js) :

    - Aucune interpolation a travers une coupure AIR ni un changement de chapitre :
      si t >= coupure alors que le dernier echantillon est avant la coupure, masque le squelette (`None`) ;
      si l'echantillon suivant est apres une coupure ou dans un autre chapitre, tient `a` sans interpoler.
    - Si un point se deplace de plus de `max_jump_frac_w` (15 % de la largeur) entre deux echantillons
      consecutifs, ce point n'est pas interpole (maintien de `a`).
    """
    if not pose_5hz:
        return None
    lo, hi = 0, len(pose_5hz) - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if float(pose_5hz[mid]["timestamp"]) <= t_sec + 1e-9:
            lo = mid
        else:
            hi = mid - 1
    a = pose_5hz[lo]
    b = pose_5hz[lo + 1] if lo + 1 < len(pose_5hz) else None
    ta = float(a["timestamp"])

    if not a.get("valid"):
        return None
    if t_sec < ta - 1e-6:
        return None

    # Si une coupure se situe entre a et t_sec (a < cut <= t), masquer le squelette jusqu'au premier echantillon apres coupure
    for c in cuts_sec:
        cf = float(c)
        if ta < cf - 1e-6 and cf <= t_sec + 1e-6:
            return None

    def _ch_id(ts: float) -> str | None:
        if not chapters:
            return None
        for ch in chapters:
            if float(ch["start_sec"]) - 1e-6 <= ts < float(ch["end_sec"]) - 1e-6:
                return str(ch["id"])
        return str(chapters[-1]["id"])

    ch_a = _ch_id(ta)
    ch_t = _ch_id(t_sec)
    if ch_a is not None and ch_t is not None and ch_a != ch_t:
        return None

    if b is None or not b.get("valid"):
        return copy.deepcopy(dict(a))
    tb = float(b["timestamp"])
    if tb <= ta or (tb - ta) > 0.45:
        return copy.deepcopy(dict(a))

    # Pas d'interpolation a travers une coupure ni un chapitre
    if any(ta < float(c) - 1e-6 and float(c) <= tb + 1e-6 for c in cuts_sec):
        return copy.deepcopy(dict(a))
    ch_b = _ch_id(tb)
    if ch_a is not None and ch_b is not None and ch_a != ch_b:
        return copy.deepcopy(dict(a))

    alpha = max(0.0, min(1.0, (t_sec - ta) / (tb - ta)))
    pts_a = a["keypoints_17"]
    pts_b = b["keypoints_17"]
    out_pts: list[list[float]] = []
    for pa, pb in zip(pts_a, pts_b):
        dx = float(pb[0]) - float(pa[0])
        dy_w = (float(pb[1]) - float(pa[1])) * float(video_aspect_h_over_w)
        dist_w = float(np.hypot(dx, dy_w))
        if dist_w > max_jump_frac_w:
            out_pts.append([float(pa[0]), float(pa[1]), float(pa[2])])
        else:
            out_pts.append([
                float(pa[0]) + dx * alpha,
                float(pa[1]) + (float(pb[1]) - float(pa[1])) * alpha,
                float(pa[2]) + (float(pb[2]) - float(pa[2])) * alpha,
            ])
    out = copy.deepcopy(dict(a))
    out["keypoints_17"] = out_pts
    return out


def filter_reliable_bones(
    keypoints_17: Sequence[Sequence[float]],
    edges: Sequence[tuple[int, int]],
    min_score: float = 0.30,
) -> list[tuple[int, int]]:
    """Retourne uniquement les os dont les deux extremites ont un score >= `min_score`."""
    return [
        (i, j)
        for i, j in edges
        if float(keypoints_17[i][2]) >= min_score and float(keypoints_17[j][2]) >= min_score
    ]


def map_export_box_to_source(
    box_xywh_export: Sequence[float],
    src_w: int,
    src_h: int,
    dst_w: int = 1280,
    dst_h: int = 720,
) -> list[float]:
    """Convertit une boite berceau `[x, y, w, h]` en pixels export (1280x720) vers pixels frame source (ex: 1920x1080)."""
    lb = compute_letterbox_params(src_w, src_h, dst_w=dst_w, dst_h=dst_h)
    sc = float(lb["scale"])
    px, py = float(lb["pad_x"]), float(lb["pad_y"])
    ex, ey, ew, eh = [float(v) for v in box_xywh_export[:4]]
    x0 = float(np.clip((ex - px) / sc, 0.0, float(src_w)))
    y0 = float(np.clip((ey - py) / sc, 0.0, float(src_h)))
    x1 = float(np.clip((ex + ew - px) / sc, 0.0, float(src_w)))
    y1 = float(np.clip((ey + eh - py) / sc, 0.0, float(src_h)))
    return [round(x0, 2), round(y0, 2), round(max(0.0, x1 - x0), 2), round(max(0.0, y1 - y0), 2)]


def resolve_pose_bbox_for_frame(
    ch_kind: str,
    is_simule: bool,
    clip_id: str,
    roi_berceau_map: Mapping[str, Sequence[float]] | None,
    src_w: int,
    src_h: int,
    dst_w: int = 1280,
    dst_h: int = 720,
) -> list[float] | None:
    """Retourne la boite `bbox_xywh` source pour `mobile_fidip`, ou `None` (image entiere).

    Regle stricte Etape 3 : la boite de berceau ne s'applique JAMAIS aux segments injectes
    (`is_simule=True` ou `ch_kind != "real"` : SyRIP, InfAnFace, visage couvert, frames gelees).
    """
    if is_simule or str(ch_kind) != "real" or not roi_berceau_map:
        return None
    raw_box = roi_berceau_map.get(clip_id)
    if raw_box is None or len(raw_box) < 4:
        return None
    box_src = map_export_box_to_source(raw_box, src_w, src_h, dst_w=dst_w, dst_h=dst_h)
    if box_src[2] <= 1.0 or box_src[3] <= 1.0:
        return None
    return box_src


def evaluate_roi_decision_rule(
    plausible_full_pct: float,
    plausible_roi_pct: float,
    mean_pts_ge_030_full: float,
    mean_pts_ge_030_roi: float,
    min_gain_pts: float = 20.0,
) -> dict[str, Any]:
    """Applique la regle deterministe pre-engagee dans `configs/demo5min.yaml` pour le defaut de la demo."""
    gain_pts = round(float(plausible_roi_pct) - float(plausible_full_pct), 2)
    pts_delta = round(float(mean_pts_ge_030_roi) - float(mean_pts_ge_030_full), 3)
    cond_plausible = gain_pts >= float(min_gain_pts)
    cond_pts = float(mean_pts_ge_030_roi) > float(mean_pts_ge_030_full)
    roi_becomes_default = bool(cond_plausible and cond_pts)
    return {
        "gain_plausible_oui_plus_partiel_pts": gain_pts,
        "cond_gain_ge_20pts": cond_plausible,
        "delta_mean_pts_ge_030": pts_delta,
        "cond_mean_pts_increased": cond_pts,
        "roi_becomes_default": roi_becomes_default,
        "selected_default_variant": "roi" if roi_becomes_default else "full",
    }


def extract_filtered_motion_4hz_segment(
    frames_rgb_4hz: Sequence[np.ndarray],
    timestamps_4hz: Sequence[float],
    fs: float = 4.0,
    band_hz: tuple[float, float] = (0.25, 0.75),
    roi_frac: float = 0.5,
) -> list[dict[str, Any]]:
    """Extrait le signal 1D de mouvement filtre (4 Hz) utilise par l'estimateur spectral (sans le modifier)."""
    n = len(frames_rgb_4hz)
    if n < 2:
        return [{"timestamp": round(float(t), 3), "value": None, "valid": False} for t in timestamps_4hz]

    grays = [cv2.resize(cv2.cvtColor(fr, cv2.COLOR_RGB2GRAY), (112, 112), interpolation=cv2.INTER_AREA) for fr in frames_rgb_4hz]
    flow = np.zeros((n, 112, 112, 2), dtype=np.float32)
    for i in range(1, n):
        flow[i] = cv2.calcOpticalFlowFarneback(
            grays[i - 1], grays[i], None, 0.5, 3, 15, 3, 5, 1.2, 0
        )

    if n < 16:
        return [{"timestamp": round(float(t), 3), "value": 0.0, "valid": False} for t in timestamps_4hz]

    sig_1d, _ = extract_flow_pca_and_oob(flow, fs=fs, band_hz=band_hz, roi_frac=roi_frac)
    if not np.isfinite(sig_1d).all() or np.std(sig_1d) < 1e-12:
        return [{"timestamp": round(float(t), 3), "value": 0.0, "valid": False} for t in timestamps_4hz]

    sig_bp = bandpass(sig_1d, fs, band_hz)
    std = float(np.std(sig_bp))
    sig_norm = (sig_bp - float(np.mean(sig_bp))) / max(std, 1e-6)
    return [
        {"timestamp": round(float(t), 3), "value": round(float(v), 4), "valid": True}
        for t, v in zip(timestamps_4hz, sig_norm)
    ]


def verify_demo5min_outputs(
    video_path: Path,
    journal_path: Path,
    expected_duration_sec: float,
    expected_w: int = 1280,
    expected_h: int = 720,
    expected_fps: float = 15.0,
    blur_measurements: Sequence[Mapping[str, Any]] | None = None,
    alerts_cfg_path: Path = DEFAULT_ALERTS_CONFIG,
) -> dict[str, Any]:
    """Verifications automatiques completes de la video et du journal 5 minutes (ou apercu 20 s)."""
    errors: list[str] = []
    warnings: list[str] = []

    size_mb = video_path.stat().st_size / (1024.0 * 1024.0)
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

    if (w, h) != (expected_w, expected_h):
        errors.append(f"Resolution attendue {expected_w}x{expected_h}, recue {w}x{h}")
    if abs(fps_v - expected_fps) > 0.1:
        errors.append(f"FPS attendu {expected_fps}, recu {fps_v}")
    if codec_name != "h264":
        errors.append(f"Codec attendu h264, recu {codec_name}")
    if abs(dur_v - expected_duration_sec) > 0.5:
        errors.append(f"Duree attendue {expected_duration_sec} s, recue {dur_v:.2f} s")

    j = json.loads(journal_path.read_text(encoding="utf-8"))
    recs = j.get("records", [])
    evs = j.get("events", [])
    pose_5hz = j.get("pose_5hz", [])
    face_5hz = j.get("face_5hz", [])
    meta = j.get("meta") or {}

    expected_n_sec = int(round(expected_duration_sec))
    if len(recs) != expected_n_sec:
        errors.append(f"Nb records 1 Hz ({len(recs)}) != {expected_n_sec}")
    expected_5hz = int(round(expected_duration_sec * 5.0))
    if len(pose_5hz) != expected_5hz or len(face_5hz) != expected_5hz:
        errors.append(f"Nb echantillons 5 Hz ({len(pose_5hz)}/{len(face_5hz)}) != {expected_5hz}")

    for idx, r in enumerate(recs):
        if not isinstance(r.get("pose_valid"), bool):
            errors.append(f"Record {idx}: pose_valid manquant")
            break
        pk = (r.get("pose") or {}).get("keypoints_17", [])
        fk = (r.get("visage") or {}).get("reperes_68", [])
        if len(pk) != 17 or len(fk) != 68:
            errors.append(f"Record {idx}: nb points invalide ({len(pk)}, {len(fk)})")
            break
        if any(not (0.0 <= float(p[0]) <= 1.0 and 0.0 <= float(p[1]) <= 1.0) for p in pk):
            errors.append(f"Record {idx}: pose hors [0, 1]")
            break
        if any(not (0.0 <= float(p[0]) <= 1.0 and 0.0 <= float(p[1]) <= 1.0) for p in fk):
            errors.append(f"Record {idx}: visage hors [0, 1]")
            break

    recalc = evaluate_alerts(recs, config_path=alerts_cfg_path)
    extra_keys = {"delai_depuis_injection_sec", "linked_injection_segment", "non_injectee"}
    stripped_evs = [{k: v for k, v in e.items() if k not in extra_keys} for e in evs]
    if stripped_evs != recalc:
        errors.append(f"events ({len(stripped_evs)}) != recalcul alerts_v0 ({len(recalc)})")

    if meta.get("blurred_video") is True and "blur_check" not in meta:
        errors.append("meta.blur_check manquant")
    if not meta.get("interpolation_note"):
        errors.append("meta.interpolation_note manquant")

    blur_summary = summarize_blur_measurements(blur_measurements) if blur_measurements is not None else meta.get("blur_check", {})
    if blur_summary and int(blur_summary.get("below_80pct_count", 0)) > 0:
        warnings.append(f"Flou < 80 % sur {blur_summary['below_80pct_count']} frames (min={blur_summary.get('min_laplacian_drop_pct')} %)")

    n_recs = max(len(recs), 1)
    p_cnt = sum(1 for r in recs if (r.get("posture") or {}).get("valid") is True)
    v_cnt = sum(1 for r in recs if (r.get("visage") or {}).get("valid") is True)
    r_cnt = sum(1 for r in recs if (r.get("respiration") or {}).get("valid") is True)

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
            "n_records_1hz": len(recs),
            "n_pose_5hz": len(pose_5hz),
            "n_face_5hz": len(face_5hz),
            "n_motion_4hz": len(j.get("motion_signal_4hz", [])),
            "n_cuts": len(j.get("cuts", [])),
            "n_chapters": len(j.get("chapters", [])),
            "n_events": len(evs),
            "events_match_recalc": stripped_evs == recalc,
            "posture_valid_pct": round(100.0 * p_cnt / n_recs, 2),
            "visage_valid_pct": round(100.0 * v_cnt / n_recs, 2),
            "respiration_valid_pct": round(100.0 * r_cnt / n_recs, 2),
        },
        "blur_check": blur_summary,
    }
