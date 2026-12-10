"""Serveur web local NANNYCARE (FastAPI + WebSocket, 127.0.0.1 uniquement, aucun appel reseau).

Sert :
- l'interface HTML/CSS/JS locale (zero CDN, zero police externe, zero telemetrie) ;
- la video exportee avec support HTTP Range (206 Partial Content) pour lecture/navigation fluide ;
- le journal JSON complet ;
- un WebSocket `/ws/replay` qui rejoue les donnees synchronisees sur l'horloge de la video ;
- le rapport matinal Markdown genere localement depuis le journal (zero image) ;
- le tableau des modeles, licences, SHA-256 et points juridiques depuis le manifeste.
"""
from __future__ import annotations

import bisect
import json
from pathlib import Path
from typing import Any

from starlette.applications import Starlette
from starlette.exceptions import HTTPException
from starlette.requests import Request
from starlette.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, Response, StreamingResponse
from starlette.routing import Mount, Route, WebSocketRoute
from starlette.staticfiles import StaticFiles
from starlette.websockets import WebSocket, WebSocketDisconnect

from nannycare.config import PROJECT_ROOT
from nannycare.demo5min_v0 import DEFAULT_DEMO5MIN_CONFIG, load_demo5min_config
from nannycare.morning_report_v0 import generate_morning_report_markdown

STATIC_DIR = Path(__file__).resolve().parent / "static"
DEFAULT_DEMO_DIR = PROJECT_ROOT / "data" / "demo_5min"
MANIFEST_PATH = PROJECT_ROOT / "configs" / "third_party_manifest.json"


def _resolve_video_path(data_dir: Path, journal: dict[str, Any]) -> Path:
    meta = journal.get("meta") or {}
    preferred = meta.get("video_filename")
    candidates: list[Path] = []
    if preferred:
        candidates.append(data_dir / str(preferred))
    candidates.extend([
        data_dir / "demo_5min.mp4",
        data_dir / "demo_5min_NON_FLOUTE.mp4",
        data_dir / "demo.mp4",
        data_dir / "demo_preview_20s.mp4",
        data_dir / "demo_preview_20s_NON_FLOUTE.mp4",
    ])
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"Aucune video de demonstration trouvee dans {data_dir}")


VARIANT_LABELS = {
    "full": "Pose : image entière (évaluée)",
    "roi": "ROI berceau (caméra fixe, non évaluée sur SyRIP)",
}


def _resolve_journal_path(data_dir: Path, variant: str = "full") -> Path:
    if variant == "roi":
        p_roi = data_dir / "journal_roi.json"
        if p_roi.is_file():
            return p_roi
        raise FileNotFoundError(f"Variante ROI introuvable : {p_roi}")
    for name in ("journal.json", "journal_preview_20s.json"):
        p = data_dir / name
        if p.is_file():
            return p
    raise FileNotFoundError(f"Aucun journal JSON trouve dans {data_dir}")


def _build_replay_index(journal: dict[str, Any]) -> dict[str, Any]:
    recs = journal.get("records") or []
    p5 = journal.get("pose_5hz") or []
    f5 = journal.get("face_5hz") or []
    m4 = journal.get("motion_signal_4hz") or []
    ref = (journal.get("respiration_reference") or {}).get("trace_1hz") or []
    return {
        "rec_ts": [float(r["timestamp"]) for r in recs],
        "p5_ts": [float(p["timestamp"]) for p in p5],
        "f5_ts": [float(f["timestamp"]) for f in f5],
        "m4_ts": [float(m["timestamp"]) for m in m4],
        "ref_ts": [float(r["timestamp"]) for r in ref],
    }


def compute_snapshot_at_time(
    journal: dict[str, Any],
    idx: dict[str, Any],
    t_sec: float,
) -> dict[str, Any]:
    """Construit l'instantanee complet synchronise sur l'horloge video `t_sec`."""
    t = max(0.0, float(t_sec))
    recs = journal.get("records") or []
    rec_ts = idx["rec_ts"]
    r_i = max(0, bisect.bisect_right(rec_ts, t) - 1) if rec_ts else 0
    rec = recs[r_i] if recs else None

    p5 = journal.get("pose_5hz") or []
    p5_ts = idx["p5_ts"]
    p_i = max(0, bisect.bisect_right(p5_ts, t) - 1) if p5_ts else 0
    pose_cur = p5[p_i] if p5 else None

    f5 = journal.get("face_5hz") or []
    f5_ts = idx["f5_ts"]
    f_i = max(0, bisect.bisect_right(f5_ts, t) - 1) if f5_ts else 0
    face_cur = f5[f_i] if f5 else None

    chapters = journal.get("chapters") or []
    active_ch = chapters[-1] if chapters else None
    for ch in chapters:
        if float(ch["start_sec"]) - 1e-6 <= t < float(ch["end_sec"]) - 1e-6:
            active_ch = ch
            break

    cuts = journal.get("cuts") or []
    recent_cut = None
    for c in cuts:
        if 0.0 <= (t - float(c["timestamp"])) <= 2.5:
            recent_cut = c
            break

    # Statut global courant d'apres les evenements alerts_v0 actifs a t
    events = journal.get("events") or []
    events_so_far = [e for e in events if float(e["timestamp"]) <= t + 1e-6]
    active_events = [
        e for e in events
        if float(e["timestamp"]) <= t + 1e-6 <= float(e.get("fin_timestamp", e["timestamp"])) + 1.5
    ]
    prio = {"NORMAL": 0, "SIGNAL_PERDU": 1, "ATTENTION": 2, "URGENT": 3}
    global_level = "NORMAL"
    for e in active_events:
        lvl = str(e.get("niveau", "NORMAL"))
        if prio.get(lvl, 0) > prio.get(global_level, 0):
            global_level = lvl

    # Fenetre glissante des 30 dernieres secondes du signal 4 Hz + reference 1 Hz
    m4 = journal.get("motion_signal_4hz") or []
    m4_ts = idx["m4_ts"]
    m_lo = bisect.bisect_left(m4_ts, max(0.0, t - 30.0))
    m_hi = bisect.bisect_right(m4_ts, t + 0.05)
    motion_win = m4[m_lo:m_hi]

    ref = (journal.get("respiration_reference") or {}).get("trace_1hz") or []
    ref_ts = idx["ref_ts"]
    ref_lo = bisect.bisect_left(ref_ts, max(0.0, t - 30.0))
    ref_hi = bisect.bisect_right(ref_ts, t + 0.05)
    ref_win = ref[ref_lo:ref_hi]

    # Historique posture des 120 dernieres secondes
    hist_lo = max(0, r_i - 119)
    posture_hist = [
        {
            "t": recs[k]["timestamp"],
            "classe": (recs[k].get("posture") or {}).get("classe", "inconnue"),
            "valid": bool((recs[k].get("posture") or {}).get("valid")),
        }
        for k in range(hist_lo, r_i + 1)
    ] if recs else []

    return {
        "type": "tick",
        "t": round(t, 3),
        "global_level": global_level,
        "record": rec,
        "pose_5hz": pose_cur,
        "face_5hz": face_cur,
        "chapter": active_ch,
        "recent_cut": recent_cut,
        "active_events": active_events,
        "events_so_far_count": len(events_so_far),
        "posture_history": posture_hist,
        "motion_window_4hz": motion_win,
        "ref_window_1hz": ref_win,
    }


def build_models_and_licences_payload(manifest_path: Path = MANIFEST_PATH) -> dict[str, Any]:
    """Construit le tableau Modeles & Licences directement depuis configs/third_party_manifest.json."""
    active_ids = {"fidip_mobile", "posture_2d", "infanface_r90jt"}
    training_map = {
        "fidip_mobile": ("COCO + SyRIP (train600 / 200R_1000S)", "Non (AIR hors SyRIP/COCO)"),
        "posture_2d": ("SyRIP (checkpoint stocke epoch=399, acc=87.0)", "Non pour AIR ; image SyRIP test82 utilisee en injection"),
        "infanface_r90jt": ("300-W + InfAnFace Train (210 images)", "Non (AIR hors InfAnFace/300-W)"),
    }
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    rows_active: list[dict[str, Any]] = []
    rows_disabled: list[dict[str, Any]] = []

    for item in manifest.get("poids", []):
        cid = item.get("id", "")
        present_now = (PROJECT_ROOT / item["chemin"]).is_file()
        entry = {
            "id": cid,
            "nom": item.get("nom", ""),
            "chemin": item.get("chemin", ""),
            "url": item.get("url", ""),
            "sha256": item.get("sha256", ""),
            "licence_code": item.get("licence_code", ""),
            "licence_poids": item.get("licence_poids", ""),
            "remarque": item.get("remarque", ""),
            "present_sur_disque": present_now,
            "actif_par_defaut": cid in active_ids,
        }
        if cid in active_ids:
            tr, in_ds = training_map.get(cid, ("Voir README auteurs", "Non"))
            entry["jeu_entrainement"] = tr
            entry["demo_dans_jeu_entrainement"] = in_ds
            rows_active.append(entry)
        else:
            rows_disabled.append(entry)

    # Ajouter les methodes sans poids actives dans la chaine par defaut
    rows_active.append({
        "id": "covered_face_rule",
        "nom": "Règle « visage couvert » (heatmap nez+bouche < 0,170)",
        "chemin": "src/nannycare/models/face_infanface.py",
        "url": "Interne (sans poids appris)",
        "sha256": "n/a (sans poids)",
        "licence_code": "Code interne projet académique",
        "licence_poids": "Aucun poids appris",
        "jeu_entrainement": "Seuil calibré sur InfAnFace Train (210 img, occlusions synthétiques)",
        "demo_dans_jeu_entrainement": "Non (AIR) — injection synthétique circulaire avec la calibration",
        "remarque": "Non validé sur données réelles d'occlusions",
        "present_sur_disque": True,
        "actif_par_defaut": True,
    })
    rows_active.append({
        "id": "respiration_spectral_old_band",
        "nom": "Estimateur respiratoire old_band_fb_smooth3 (méthode classique non apprise)",
        "chemin": "src/nannycare/models/respiration_v1.py + configs/respiration_v1.yaml",
        "url": "Interne (Farneback 112×112 + PCA + FFT)",
        "sha256": "db548dfc95ab383f8670638f3d5d15a14e929803e39bde385f5463cad091b2eb (YAML)",
        "licence_code": "Code interne projet académique",
        "licence_poids": "Méthode classique non apprise (aucun poids)",
        "jeu_entrainement": "Seuils calibrés sur AIR-125 + AIR-400 ; estimation indépendante = LOGO imbriqué",
        "demo_dans_jeu_entrainement": "Oui pour les seuils (pas un test indépendant)",
        "remarque": "Signal secondaire, 30 s d'historique requis, ne déclenche pas d'alerte seul",
        "present_sur_disque": True,
        "actif_par_defaut": True,
    })

    return {
        "active_components": rows_active,
        "disabled_components": rows_disabled,
        "repos": manifest.get("depots", []),
        "datasets": manifest.get("datasets", []),
        "legal_notices": [
            "Demande de brevet US 2024/0193809 A1 (« Infant 2D pose estimation and posture detection system », Northeastern University) à porter à la connaissance de l'encadrant (aucune conclusion juridique).",
            "Aucun composant AGPL-3.0 (Ultralytics YOLO) n'est chargé ni présent dans la chaîne par défaut.",
            "DeepPhys (DeepPhys_Deep_Body_best.pth) est désactivé et non évalué de façon indépendante.",
            "Aucun modèle d'expressions faciales n'est utilisé ni revendiqué dans le projet.",
            "Prototype académique à usage strictement local, pas un dispositif médical.",
        ],
    }


def create_app(data_dir: str | Path = DEFAULT_DEMO_DIR) -> Starlette:
    """Fabrique l'application ASGI locale (Starlette/FastAPI-core + Uvicorn) liee a `data_dir`."""
    demo_dir = Path(data_dir).resolve()
    state_cache: dict[str, Any] = {"variants": {}, "video_path": None}

    def _default_variant_from_config() -> str:
        default_v = "full"
        if DEFAULT_DEMO5MIN_CONFIG.is_file():
            cfg, _ = load_demo5min_config(DEFAULT_DEMO5MIN_CONFIG)
            proto = cfg.get("roi_berceau_protocol") or {}
            cand = str(proto.get("default_variant", "full"))
            if cand in ("full", "roi"):
                default_v = cand
        if default_v == "roi" and not (demo_dir / "journal_roi.json").is_file():
            default_v = "full"
        return default_v

    def _ensure_loaded(variant: str = "full") -> tuple[dict[str, Any], dict[str, Any], Path]:
        v = "roi" if variant == "roi" else "full"
        if v not in state_cache["variants"]:
            jp = _resolve_journal_path(demo_dir, variant=v)
            journal = json.loads(jp.read_text(encoding="utf-8"))
            idx = _build_replay_index(journal)
            state_cache["variants"][v] = (journal, idx)
            if state_cache["video_path"] is None:
                state_cache["video_path"] = _resolve_video_path(demo_dir, journal)
        journal, idx = state_cache["variants"][v]
        return journal, idx, state_cache["video_path"]

    async def get_index(request: Request) -> HTMLResponse:
        html_path = STATIC_DIR / "index.html"
        return HTMLResponse(
            content=html_path.read_text(encoding="utf-8"),
            headers={
                "Content-Security-Policy": (
                    "default-src 'self'; script-src 'self'; style-src 'self'; "
                    "img-src 'self' data:; media-src 'self'; connect-src 'self' ws://127.0.0.1:* ws://localhost:*; "
                    "font-src 'self'; frame-ancestors 'none'"
                ),
                "Cache-Control": "no-store",
            },
        )

    async def get_health(request: Request) -> JSONResponse:
        journal, _, vp = _ensure_loaded()
        meta = journal.get("meta") or {}
        return JSONResponse({
            "status": "ok",
            "host_policy": "127.0.0.1_only",
            "mode": "relecture_journal_websocket",
            "video_file": vp.name,
            "duration_sec": meta.get("duration_sec"),
            "blurred_video": meta.get("blurred_video"),
            "n_records": len(journal.get("records") or []),
            "n_events": len(journal.get("events") or []),
        })

    async def get_variants(request: Request) -> JSONResponse:
        roi_avail = (demo_dir / "journal_roi.json").is_file()
        return JSONResponse({
            "default_variant": _default_variant_from_config(),
            "variants": [
                {"id": "full", "label": VARIANT_LABELS["full"], "available": True},
                {"id": "roi", "label": VARIANT_LABELS["roi"], "available": roi_avail},
            ],
        })

    async def get_journal(request: Request) -> JSONResponse:
        variant = request.query_params.get("variant") or _default_variant_from_config()
        try:
            journal, _, _ = _ensure_loaded(variant)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        return JSONResponse(journal)

    async def get_models(request: Request) -> JSONResponse:
        return JSONResponse(build_models_and_licences_payload())

    async def get_display_config(request: Request) -> JSONResponse:
        default_disp = {
            "min_keypoint_score_reliable": 0.30,
            "max_interp_jump_frac_w": 0.15,
            "cut_guard_sec": 1.5,
            "interp_drift_alert_frac_w": 0.03,
            "reliable_points_only_default": True,
        }
        if DEFAULT_DEMO5MIN_CONFIG.is_file():
            cfg, _ = load_demo5min_config(DEFAULT_DEMO5MIN_CONFIG)
            disp = dict(default_disp)
            disp.update(cfg.get("display") or {})
            return JSONResponse(disp)
        return JSONResponse(default_disp)

    async def get_morning_report(request: Request) -> Response:
        variant = request.query_params.get("variant") or _default_variant_from_config()
        try:
            journal, _, _ = _ensure_loaded(variant)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        download = request.query_params.get("download", "").lower() in ("1", "true", "yes")
        vlabel = VARIANT_LABELS["roi" if variant == "roi" else "full"]
        base_title = (journal.get("meta") or {}).get("scenario_title", "Rapport matinal NANNYCARE — Démonstration 5 minutes")
        md = generate_morning_report_markdown(
            records=journal.get("records") or [],
            events=journal.get("events") or [],
            title=f"{base_title} [{vlabel}]",
            scenario_nature=f"mixte (réel AIR-125 RGB + segments injectés étiquetés SIMULÉ ; variante : {vlabel})",
        )
        headers = {"Cache-Control": "no-store"}
        if download:
            suffix = "_roi" if variant == "roi" else ""
            headers["Content-Disposition"] = f'attachment; filename="rapport_matinal_nannycare{suffix}.md"'
        return PlainTextResponse(content=md, media_type="text/markdown; charset=utf-8", headers=headers)

    async def get_video(request: Request) -> Response:
        _, _, vp = _ensure_loaded()
        file_size = vp.stat().st_size
        range_header = request.headers.get("range")
        if not range_header:
            return FileResponse(str(vp), media_type="video/mp4", headers={"Accept-Ranges": "bytes"})

        try:
            unit, rng = range_header.strip().split("=", 1)
            if unit != "bytes":
                raise ValueError("Unsupported range unit")
            start_s, end_s = rng.split("-", 1)
            start = int(start_s) if start_s else 0
            end = int(end_s) if end_s else file_size - 1
            end = min(end, file_size - 1)
            if start < 0 or start > end or start >= file_size:
                raise HTTPException(status_code=416, detail="Range invalide")
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=416, detail=f"En-tete Range invalide: {exc}")

        chunk_len = end - start + 1

        def _iter_file():
            with open(vp, "rb") as f:
                f.seek(start)
                remaining = chunk_len
                while remaining > 0:
                    data = f.read(min(65536, remaining))
                    if not data:
                        break
                    remaining -= len(data)
                    yield data

        headers = {
            "Content-Range": f"bytes {start}-{end}/{file_size}",
            "Accept-Ranges": "bytes",
            "Content-Length": str(chunk_len),
        }
        return StreamingResponse(_iter_file(), status_code=206, media_type="video/mp4", headers=headers)

    async def ws_replay(websocket: WebSocket) -> None:
        await websocket.accept()
        cur_variant = _default_variant_from_config()
        journal, idx, _ = _ensure_loaded(cur_variant)
        try:
            snap0 = compute_snapshot_at_time(journal, idx, 0.0)
            snap0["variant"] = cur_variant
            await websocket.send_json(snap0)
            while True:
                msg = await websocket.receive_json()
                mtype = msg.get("type")
                if mtype == "set_variant":
                    req_v = "roi" if msg.get("variant") == "roi" else "full"
                    if req_v == "roi" and not (demo_dir / "journal_roi.json").is_file():
                        req_v = "full"
                    cur_variant = req_v
                    journal, idx, _ = _ensure_loaded(cur_variant)
                    t_sec = float(msg.get("t", 0.0))
                    snap = compute_snapshot_at_time(journal, idx, t_sec)
                    snap["variant"] = cur_variant
                    await websocket.send_json(snap)
                elif mtype in ("sync", "seek"):
                    if msg.get("variant") in ("full", "roi") and msg.get("variant") != cur_variant:
                        req_v = str(msg["variant"])
                        if req_v == "full" or (demo_dir / "journal_roi.json").is_file():
                            cur_variant = req_v
                            journal, idx, _ = _ensure_loaded(cur_variant)
                    t_sec = float(msg.get("t", 0.0))
                    snap = compute_snapshot_at_time(journal, idx, t_sec)
                    snap["variant"] = cur_variant
                    await websocket.send_json(snap)
                elif mtype == "ping":
                    await websocket.send_json({"type": "pong"})
        except WebSocketDisconnect:
            return

    routes = [
        Route("/", get_index, methods=["GET"]),
        Route("/api/health", get_health, methods=["GET"]),
        Route("/api/variants", get_variants, methods=["GET"]),
        Route("/api/journal", get_journal, methods=["GET"]),
        Route("/api/display-config", get_display_config, methods=["GET"]),
        Route("/api/models", get_models, methods=["GET"]),
        Route("/api/morning-report", get_morning_report, methods=["GET"]),
        Route("/api/video", get_video, methods=["GET"]),
        WebSocketRoute("/ws/replay", ws_replay),
        Mount("/static", app=StaticFiles(directory=str(STATIC_DIR)), name="static"),
    ]
    return Starlette(routes=routes)
