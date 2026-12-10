"""Tests Phase 6 : fonctions pures demo5min, API FastAPI, WebSocket, absence reseau et test fumee navigateur headless."""
from __future__ import annotations

import asyncio
import json
import re
import shutil
import socket
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import httpx
import numpy as np
import pytest
import uvicorn

from nannycare.config import PROJECT_ROOT
from nannycare.demo5min_v0 import (
    annotate_demo5min_events,
    apply_pose_based_covered_face_patch,
    compute_experimental_face_ratios,
    compute_video_content_rect,
    evaluate_roi_decision_rule,
    filter_reliable_bones,
    interpolate_pose_5hz_safe,
    map_export_box_to_source,
    resolve_pose_bbox_for_frame,
    validate_no_injection_overlaps_cut,
)
from nannycare.demo_app import create_app
from nannycare.demo_app.server import STATIC_DIR
from nannycare.demo_export_v0 import apply_face_blur_and_measure, write_h264_mp4


# ---------------------------------------------------------------------------
# 1. Tests des fonctions pures (coupures, ratios experimentaux, patch, delais)
# ---------------------------------------------------------------------------

def test_validate_no_injection_overlaps_cut() -> None:
    chapters_ok = [
        {"id": "ch1", "start_sec": 0.0, "end_sec": 122.0, "simule": False},
        {"id": "ch2", "start_sec": 122.0, "end_sec": 162.0, "simule": True},
    ]
    assert validate_no_injection_overlaps_cut(chapters_ok, [60.0, 120.0, 180.0]) == []

    chapters_bad = [
        {"id": "ch_overlap", "start_sec": 115.0, "end_sec": 135.0, "simule": True},
    ]
    errs = validate_no_injection_overlaps_cut(chapters_bad, [60.0, 120.0])
    assert len(errs) == 1 and "120.0" in errs[0]


def test_compute_experimental_face_ratios() -> None:
    assert compute_experimental_face_ratios(None, valid=False) == (None, None)
    pts = np.zeros((68, 2), dtype=np.float32)
    # Bouche largeur 20 (48->54), hauteur 6 (61-67, 62-66, 63-65) -> ratio 0.30
    pts[48] = [100.0, 200.0]
    pts[54] = [120.0, 200.0]
    for top, bot in ((61, 67), (62, 66), (63, 65)):
        pts[top] = [110.0, 197.0]
        pts[bot] = [110.0, 203.0]
    # Oeil gauche & droit largeur 10, hauteur 2.5 -> EAR 0.25
    pts[36], pts[39] = [80.0, 150.0], [90.0, 150.0]
    pts[37], pts[41] = [83.0, 148.75], [83.0, 151.25]
    pts[38], pts[40] = [87.0, 148.75], [87.0, 151.25]
    pts[42], pts[45] = [130.0, 150.0], [140.0, 150.0]
    pts[43], pts[47] = [133.0, 148.75], [133.0, 151.25]
    pts[44], pts[46] = [137.0, 148.75], [137.0, 151.25]

    mouth, eye = compute_experimental_face_ratios(pts, valid=True)
    assert mouth == pytest.approx(0.30, abs=1e-3)
    assert eye == pytest.approx(0.25, abs=1e-3)


def test_apply_pose_based_covered_face_patch() -> None:
    frame = np.full((360, 640, 3), 200, dtype=np.uint8)
    rng = np.random.default_rng(42)
    patched, box = apply_pose_based_covered_face_patch(frame, [200.0, 100.0, 100.0, 100.0], rng)
    assert box is not None
    x0, y0, x1, y1 = box
    assert float(patched[y0:y1, x0:x1].mean()) < 50.0
    # Hors zone patch : inchange
    assert int(patched[10, 10, 0]) == 200


def test_annotate_demo5min_events_linked_missed_and_non_injected() -> None:
    injected = [
        {"segment": "ch2_couvert", "cause": "visage_couvert", "start_sec": 122.0, "end_sec": 162.0, "expected_levels": ["URGENT"]},
        {"segment": "ch4_ventre", "cause": "posture_ventre", "start_sec": 182.0, "end_sec": 222.0, "expected_levels": ["ATTENTION", "URGENT"]},
    ]
    events = [
        {"timestamp": 30.0, "niveau": "ATTENTION", "causes": ["posture_ventre"]},
        {"timestamp": 189.0, "niveau": "ATTENTION", "causes": ["posture_ventre"]},
        {"timestamp": 202.0, "niveau": "URGENT", "causes": ["posture_ventre"]},
    ]
    evs, inj = annotate_demo5min_events(events, injected)
    assert evs[0]["non_injectee"] is True and evs[0]["delai_depuis_injection_sec"] is None
    assert evs[1]["non_injectee"] is False and evs[1]["delai_depuis_injection_sec"] == 7.0
    assert evs[2]["non_injectee"] is False and evs[2]["delai_depuis_injection_sec"] == 20.0
    assert inj[0]["missed"] is True and inj[0]["detected"] is False
    assert inj[1]["detected"] is True and inj[1]["delay_first_alert_sec"] == 7.0 and inj[1]["delay_urgent_sec"] == 20.0


def test_pose_interpolation_blocked_across_cut_and_chapter() -> None:
    p_a = {"timestamp": 59.8, "valid": True, "keypoints_17": [[0.20, 0.30, 0.8]] * 17}
    p_b = {"timestamp": 60.0, "valid": True, "keypoints_17": [[0.70, 0.60, 0.8]] * 17}
    p_c = {"timestamp": 60.2, "valid": True, "keypoints_17": [[0.72, 0.62, 0.8]] * 17}
    # Avant la coupure 60.0 s : ne doit PAS interpoler vers p_b (tient p_a)
    res_before = interpolate_pose_5hz_safe([p_a, p_b, p_c], t_sec=59.9, cuts_sec=[60.0])
    assert res_before is not None
    assert res_before["keypoints_17"][0][0] == pytest.approx(0.20, abs=1e-6)

    # Juste apres la coupure avant le premier echantillon post-coupure (ex: coupure a 59.95 s, t=59.97 s) -> masque (None)
    res_after_cut = interpolate_pose_5hz_safe([p_a, p_b], t_sec=59.97, cuts_sec=[59.95])
    assert res_after_cut is None

    # Frontiere de chapitre (sans coupure) : ne doit PAS interpoler entre ch1 et ch2
    chapters = [
        {"id": "ch1", "start_sec": 0.0, "end_sec": 122.0},
        {"id": "ch2", "start_sec": 122.0, "end_sec": 162.0},
    ]
    p_ch1 = {"timestamp": 121.8, "valid": True, "keypoints_17": [[0.25, 0.25, 0.9]] * 17}
    p_ch2 = {"timestamp": 122.0, "valid": True, "keypoints_17": [[0.65, 0.65, 0.9]] * 17}
    res_ch = interpolate_pose_5hz_safe([p_ch1, p_ch2], t_sec=121.9, cuts_sec=[], chapters=chapters)
    assert res_ch is not None
    assert res_ch["keypoints_17"][0][0] == pytest.approx(0.25, abs=1e-6)


def test_pose_interpolation_blocks_jump_gt_15pct_width_and_filters_bones() -> None:
    pts_a = [[0.20, 0.50, 0.80] for _ in range(17)]
    pts_b = [[0.20, 0.50, 0.80] for _ in range(17)]
    # Point 0 saute de +0.22 (> 15 % largeur) -> NE PAS interpoler
    pts_b[0] = [0.42, 0.50, 0.80]
    # Point 1 bouge de +0.04 (<= 15 % largeur) -> interpoler a mi-chemin (0.22)
    pts_b[1] = [0.24, 0.50, 0.80]
    # Point 2 score faible 0.20 (< 0.30)
    pts_a[2] = [0.30, 0.50, 0.20]
    pts_b[2] = [0.30, 0.50, 0.20]

    seq = [
        {"timestamp": 1.0, "valid": True, "keypoints_17": pts_a},
        {"timestamp": 1.2, "valid": True, "keypoints_17": pts_b},
    ]
    mid = interpolate_pose_5hz_safe(seq, t_sec=1.1, max_jump_frac_w=0.15)
    assert mid is not None
    assert mid["keypoints_17"][0][0] == pytest.approx(0.20, abs=1e-6)
    assert mid["keypoints_17"][1][0] == pytest.approx(0.22, abs=1e-6)

    bones = filter_reliable_bones(mid["keypoints_17"], [(0, 1), (0, 2), (1, 2)], min_score=0.30)
    assert bones == [(0, 1)]


def test_compute_video_content_rect_three_window_sizes() -> None:
    # 16:9 exact
    r1 = compute_video_content_rect(960, 540, 1280, 720)
    assert (r1["offset_x"], r1["offset_y"], r1["draw_w"], r1["draw_h"]) == (0.0, 0.0, 960.0, 540.0)
    # Non-16:9 large (bandes laterales 160 px de chaque cote)
    r2 = compute_video_content_rect(960, 360, 1280, 720)
    assert (r2["offset_x"], r2["offset_y"], r2["draw_w"], r2["draw_h"]) == (160.0, 0.0, 640.0, 360.0)
    # Non-16:9 haut (bandes haut/bas 90 px de chaque cote)
    r3 = compute_video_content_rect(640, 540, 1280, 720)
    assert (r3["offset_x"], r3["offset_y"], r3["draw_w"], r3["draw_h"]) == (0.0, 90.0, 640.0, 360.0)


def test_score_pose_review_single_and_dual() -> None:
    import sys
    scripts_dir = str(PROJECT_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from score_pose_review import score_dual_review, score_single_review

    rows_a = [
        {"temps": 5.0, "confiance": 0.2, "label": "oui"},
        {"temps": 15.0, "confiance": 0.2, "label": "partiel"},
        {"temps": 25.0, "confiance": 0.1, "label": "non"},
        {"temps": 35.0, "confiance": 0.2, "label": "oui"},
    ]
    rows_b = [
        {"temps": 5.0, "confiance": 0.2, "label": "oui"},
        {"temps": 15.0, "confiance": 0.2, "label": "partiel"},
        {"temps": 25.0, "confiance": 0.1, "label": "non"},
        {"temps": 35.0, "confiance": 0.2, "label": "partiel"},
    ]
    sa = score_single_review(rows_a)
    assert sa["plausible_strict_oui_pct"] == 50.0
    assert sa["plausible_oui_ou_partiel_pct"] == 75.0
    dual = score_dual_review(rows_a, rows_b)
    assert dual["n_common"] == 4
    assert dual["exact_agreement_pct"] == 75.0
    assert dual["consensus_oui_ou_partiel_pct"] == 75.0


# ---------------------------------------------------------------------------
# 2. Fixture dossier demo synthetique floute (pour API, WS et navigateur headless)
# ---------------------------------------------------------------------------

def _create_synthetic_blurred_demo_dir(root_dir: Path) -> Path:
    rng = np.random.default_rng(7)
    frames = []
    for _ in range(30):  # 2 secondes a 15 fps
        fr = rng.integers(30, 220, size=(360, 640, 3), dtype=np.uint8)
        fr_blur, _ = apply_face_blur_and_measure(fr, [220, 80, 420, 280])
        frames.append(fr_blur)
    write_h264_mp4(frames, root_dir / "demo_5min.mp4", fps=15.0)

    journal = {
        "meta": {
            "scenario_id": "test_synth_demo",
            "scenario_title": "Test unitaire NANNYCARE",
            "selection_note": "Test synthetique floute",
            "render_mode": "simulation : relecture d'un fichier",
            "interpolation_note": "5 Hz interpole",
            "duration_sec": 2.0,
            "fps": 15.0,
            "resolution": [640, 360],
            "video_filename": "demo_5min.mp4",
            "blurred_video": True,
            "blur_check": {"n_frames_total": 30, "fallback_frames": 0, "min_laplacian_drop_pct": 95.0, "below_80pct_count": 0},
            "alerts_config_sha256": "0" * 64,
            "respiration_config_sha256": "1" * 64,
            "latency": {
                "note": "machine de developpement, non mesure sur cible embarquee",
                "device": "cpu",
                "pose_mean_ms": 40.0,
                "posture_mean_ms": 2.0,
                "face_mean_ms": 95.0,
                "frame_to_decision_mean_ms": 137.0,
                "frame_to_decision_p95_ms": 180.0,
                "respiration_window_mean_ms": 1200.0,
            },
        },
        "chapters": [
            {"id": "ch1", "label": "1. Test réel", "start_sec": 0.0, "end_sec": 2.0, "simule": False, "kind": "real", "description": "test"}
        ],
        "cuts": [],
        "records": [
            {
                "timestamp": float(s),
                "simule": False,
                "segment": "ch1",
                "chapter_id": "ch1",
                "pose_valid": True,
                "pose": {"valid": True, "confidence": 0.45, "keypoints_17": [[0.5, 0.5, 0.5]] * 17},
                "posture": {"classe": "dos", "classe_checkpoint": "Supine", "probabilites": {"Supine": 0.9, "Prone": 0.1}, "confiance": 0.9, "valid": True},
                "visage": {
                    "reperes_68": [[0.5, 0.4]] * 68,
                    "score_par_repere": [0.4] * 68,
                    "couvert": False,
                    "confiance": 0.42,
                    "valid": True,
                    "mouth_open_ratio_exp": 0.18,
                    "eye_open_ratio_exp": 0.27,
                },
                "respiration": {"rate_bpm": None, "confidence": 0.0, "valid": False, "fallback_used": True, "status": "en_attente", "reason": "30 s"},
            }
            for s in (0, 1)
        ],
        "pose_5hz": [{"timestamp": round(i * 0.2, 1), "valid": True, "confidence": 0.45, "keypoints_17": [[0.5, 0.5, 0.5]] * 17} for i in range(10)],
        "face_5hz": [{"timestamp": round(i * 0.2, 1), "valid": True, "couvert": False, "reperes_68": [[0.5, 0.4]] * 68, "mouth_open_ratio_exp": 0.18, "eye_open_ratio_exp": 0.27} for i in range(10)],
        "motion_signal_4hz": [{"timestamp": round(i * 0.25, 2), "value": float(np.sin(i)), "valid": True} for i in range(8)],
        "respiration_reference": {"sample_hz": 1.0, "note": "test", "trace_1hz": [{"timestamp": 0.0, "waveform_norm": 0.1, "ref_rate_bpm": None}, {"timestamp": 1.0, "waveform_norm": -0.1, "ref_rate_bpm": None}]},
        "events": [],
        "injected_events": [],
    }
    (root_dir / "journal.json").write_text(json.dumps(journal), encoding="utf-8")
    return root_dir


# ---------------------------------------------------------------------------
# 3. Tests API FastAPI, WebSocket, confidentialite & absence d'acces reseau
# ---------------------------------------------------------------------------

async def _asgi_websocket_roundtrip(app, path: str, outbound_messages: list[dict]) -> list[dict]:
    """Pilote directement le protocole ASGI WebSocket en memoire (aucun socket requis)."""
    in_queue: asyncio.Queue = asyncio.Queue()
    await in_queue.put({"type": "websocket.connect"})
    for m in outbound_messages:
        await in_queue.put({"type": "websocket.receive", "text": json.dumps(m)})
    await in_queue.put({"type": "websocket.disconnect", "code": 1000})

    received: list[dict] = []

    async def receive():
        return await in_queue.get()

    async def send(msg):
        if msg["type"] == "websocket.send" and "text" in msg:
            received.append(json.loads(msg["text"]))

    scope = {
        "type": "websocket",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "scheme": "ws",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": [],
        "client": ("127.0.0.1", 0),
        "server": ("127.0.0.1", 8765),
        "subprotocols": [],
    }
    await app(scope, receive, send)
    return received


def test_fastapi_endpoints_websocket_and_no_network(tmp_path: Path) -> None:
    demo_dir = _create_synthetic_blurred_demo_dir(tmp_path)
    app = create_app(data_dir=demo_dir)

    async def _run_all() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
            r_idx = await client.get("/")
            assert r_idx.status_code == 200
            assert "Content-Security-Policy" in r_idx.headers
            assert "NANNYCARE" in r_idx.text
            assert "simulation : relecture d'un fichier" in r_idx.text.lower()
            assert "squelette = sortie brute du modèle, des erreurs sont possibles" in r_idx.text.lower()
            assert "points fiables seulement" in r_idx.text.lower()

            dcfg = (await client.get("/api/display-config")).json()
            assert dcfg["min_keypoint_score_reliable"] == pytest.approx(0.30)
            assert dcfg["max_interp_jump_frac_w"] == pytest.approx(0.15)
            assert dcfg["reliable_points_only_default"] is True

            # Absence de mentions interdites (capteurs/emotions inexistants ou formulations rassurantes)
            lower_html = r_idx.text.lower()
            for forbidden in ("sleeping peacefully", "température", "niveau sonore", "couches", "pleure", "douleur", "sourit"):
                assert forbidden not in lower_html, f"Terme interdit trouve dans index.html : {forbidden}"

            assert (await client.get("/api/health")).json()["host_policy"] == "127.0.0.1_only"
            assert len((await client.get("/api/journal")).json()["records"]) == 2
            mods = (await client.get("/api/models")).json()
            assert len(mods["active_components"]) >= 4
            assert any("US 2024/0193809" in n for n in mods["legal_notices"])

            r_mr = await client.get("/api/morning-report?download=1")
            assert r_mr.status_code == 200
            assert "attachment" in r_mr.headers.get("content-disposition", "")
            assert "dispositif médical" in r_mr.text.lower()

            r_vid = await client.get("/api/video", headers={"Range": "bytes=0-1023"})
            assert r_vid.status_code == 206
            assert len(r_vid.content) == 1024

        ws_msgs = await _asgi_websocket_roundtrip(
            app, "/ws/replay", [{"type": "sync", "t": 1.0}, {"type": "ping"}]
        )
        assert len(ws_msgs) == 3
        assert ws_msgs[0]["type"] == "tick"
        assert ws_msgs[0]["record"]["posture"]["classe"] == "dos"
        assert ws_msgs[1]["t"] == 1.0
        assert ws_msgs[1]["record"]["visage"]["mouth_open_ratio_exp"] == pytest.approx(0.18)
        assert ws_msgs[2]["type"] == "pong"

    asyncio.run(_run_all())


def test_no_external_urls_and_loopback_only_policy() -> None:
    for sf in sorted(STATIC_DIR.glob("*")):
        if sf.is_file():
            txt = sf.read_text(encoding="utf-8")
            urls = re.findall(r"https?://[^\s'\"<>]+", txt)
            assert urls == [], f"URL externe interdite dans {sf.name}: {urls}"
    run_txt = (PROJECT_ROOT / "scripts/run_demo_app.py").read_text(encoding="utf-8")
    assert 'LOOPBACK_ONLY_HOST = "127.0.0.1"' in run_txt
    assert "0.0.0.0" not in run_txt


# ---------------------------------------------------------------------------
# 4. Test de fumee en navigateur sans interface graphique (video floutee + tmp supprime)
# ---------------------------------------------------------------------------

def _find_headless_browser() -> str | None:
    for p in (
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    ):
        if Path(p).is_file():
            return p
    return shutil.which("msedge") or shutil.which("chrome") or shutil.which("chromium")


def test_headless_browser_smoke_on_blurred_video() -> None:
    browser = _find_headless_browser()
    if not browser:
        pytest.skip("Aucun navigateur Chromium/Edge local installe pour le test fumee headless")

    with tempfile.TemporaryDirectory(prefix="nannycare_smoke_") as tmpdir:
        tmp_p = Path(tmpdir)
        demo_dir = _create_synthetic_blurred_demo_dir(tmp_p / "demo")
        app = create_app(data_dir=demo_dir)

        # Trouver un port libre sur 127.0.0.1
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]

        config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
        server = uvicorn.Server(config)
        th = threading.Thread(target=server.run, daemon=True)
        th.start()
        try:
            # Attendre demarrage serveur local (skip propre si l'environnement interdit le bind local 127.0.0.1)
            server_ready = False
            for _ in range(40):
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                    if s.connect_ex(("127.0.0.1", port)) == 0:
                        server_ready = True
                        break
                time.sleep(0.05)
            if not server_ready:
                pytest.skip("Bind socket 127.0.0.1 bloque par l'environnement")

            url = f"http://127.0.0.1:{port}/"
            shot_path = tmp_p / "smoke_blurred_only.png"
            # 1. Dump DOM apres execution JS + WebSocket
            res_dom = subprocess.run(
                [browser, "--headless=new", "--disable-gpu", "--no-sandbox", "--virtual-time-budget=4000", "--dump-dom", url],
                capture_output=True, text=True, timeout=30,
            )
            assert res_dom.returncode == 0
            dom = res_dom.stdout
            assert "Dos (Supine)" in dom, "La carte Posture n'a pas recu les valeurs via WebSocket"
            assert "Détecté · Dégagé" in dom, "La carte Visage n'a pas recu les valeurs via WebSocket"
            assert "137 ms" in dom, "La carte Latence n'a pas recu les valeurs du journal"
            assert "CONSOLE ERROR" not in res_dom.stderr.upper()

            # 2. Capture d'essai sur la video floutee uniquement, dans tmpdir supprime automatiquement
            res_shot = subprocess.run(
                [browser, "--headless=new", "--disable-gpu", "--no-sandbox", "--window-size=1920,1080",
                 "--virtual-time-budget=2000", f"--screenshot={shot_path}", url],
                capture_output=True, text=True, timeout=30,
            )
            assert res_shot.returncode == 0
            assert shot_path.is_file() and shot_path.stat().st_size > 10_000
        finally:
            server.should_exit = True
            th.join(timeout=5)
            import gc
            gc.collect()
            time.sleep(0.25)
    # Le dossier temporaire (incluant smoke_blurred_only.png) est supprime en sortie du bloc with
    assert not tmp_p.exists()


def test_headless_alignment_on_three_window_sizes() -> None:
    """Verifie en navigateur headless que la pose synthetique tombe sur le pixel attendu (hors bandes noires) sur 3 tailles."""
    browser = _find_headless_browser()
    if not browser:
        pytest.skip("Aucun navigateur Chromium/Edge local installe")
    import sys
    scripts_dir = str(PROJECT_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from diagnose_pose_overlay import _run_synthetic_alignment_test

    with tempfile.TemporaryDirectory(prefix="nannycare_align_") as tmpdir:
        try:
            results = _run_synthetic_alignment_test(browser, Path(tmpdir))
        except RuntimeError as exc:
            if "Serveur local non demarre" in str(exc):
                pytest.skip("Bind socket 127.0.0.1 bloque par l'environnement")
            raise
        assert len(results) == 3
        for item in results:
            assert item["max_error_px"] is not None
            assert item["max_error_px"] <= 2.0, f"Decalage d'alignement sur {item['window_case']}: {item['max_error_px']} px"


# ---------------------------------------------------------------------------
# 5. Tests Etape 3 : ROI berceau, recadrage, commutateur, regle A/B, SHA-256
# ---------------------------------------------------------------------------

def test_roi_berceau_never_applied_to_injected_frames() -> None:
    roi_map = {"clip_001": [300, 100, 600, 500], "clip_003": [300, 100, 600, 500]}
    # Frames reelles AIR -> boite appliquee
    box_real = resolve_pose_bbox_for_frame("real", False, "clip_001", roi_map, 1920, 1080, 1280, 720)
    assert box_real is not None and box_real == [450.0, 150.0, 900.0, 750.0]

    # Segments injectes (visage couvert, SyRIP ventre, frames gelees) -> JAMAIS de boite berceau
    for kind in ("covered_face_patch", "prone_syrip_image", "frozen_frames"):
        assert resolve_pose_bbox_for_frame(kind, True, "clip_003", roi_map, 1920, 1080, 1280, 720) is None
        assert resolve_pose_bbox_for_frame(kind, False, "clip_003", roi_map, 1920, 1080, 1280, 720) is None
    assert resolve_pose_bbox_for_frame("real", True, "clip_001", roi_map, 1920, 1080, 1280, 720) is None


def test_roi_crop_mapping_and_roundtrip_to_image_coords() -> None:
    from nannycare.demo_export_v0 import normalize_pose_keypoints

    # Boite 1280x720 [320, 180, 640, 360] -> exact 1920x1080 [480, 270, 960, 540]
    src_box = map_export_box_to_source([320, 180, 640, 360], 1920, 1080, 1280, 720)
    assert src_box == [480.0, 270.0, 960.0, 540.0]
    # Centre de cette boite source = (960, 540) -> retour normalise [0.5, 0.5]
    kpts = np.zeros((17, 2), dtype=np.float32)
    kpts[0] = [src_box[0] + 0.5 * src_box[2], src_box[1] + 0.5 * src_box[3]]
    kpts[1] = [src_box[0], src_box[1]]
    scores = np.full((17,), 0.8, dtype=np.float32)
    norm = normalize_pose_keypoints(kpts, scores, 1920, 1080, 1280, 720, valid=True)
    assert norm[0][:2] == [pytest.approx(0.5, abs=1e-4), pytest.approx(0.5, abs=1e-4)]
    assert norm[1][:2] == [pytest.approx(0.25, abs=1e-4), pytest.approx(0.25, abs=1e-4)]


def test_variant_switcher_api_websocket_and_morning_report(tmp_path: Path) -> None:
    demo_dir = _create_synthetic_blurred_demo_dir(tmp_path)
    j_full = json.loads((demo_dir / "journal.json").read_text(encoding="utf-8"))
    j_roi = json.loads(json.dumps(j_full))
    j_roi["meta"]["pose_variant_id"] = "roi"
    j_roi["records"][0]["posture"]["classe"] = "ventre"
    (demo_dir / "journal_roi.json").write_text(json.dumps(j_roi), encoding="utf-8")

    app = create_app(data_dir=demo_dir)

    async def _run() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
            vinfo = (await client.get("/api/variants")).json()
            assert vinfo["default_variant"] == "full"
            assert {v["id"]: v["available"] for v in vinfo["variants"]} == {"full": True, "roi": True}

            jf = (await client.get("/api/journal?variant=full")).json()
            jr = (await client.get("/api/journal?variant=roi")).json()
            assert jf["records"][0]["posture"]["classe"] == "dos"
            assert jr["records"][0]["posture"]["classe"] == "ventre"

            mr_roi = (await client.get("/api/morning-report?variant=roi")).text
            assert "ROI berceau (caméra fixe, non évaluée sur SyRIP)" in mr_roi

        ws_msgs = await _asgi_websocket_roundtrip(
            app, "/ws/replay", [{"type": "set_variant", "variant": "roi", "t": 0.0}]
        )
        assert ws_msgs[0]["variant"] == "full"
        assert ws_msgs[0]["record"]["posture"]["classe"] == "dos"
        assert ws_msgs[1]["variant"] == "roi"
        assert ws_msgs[1]["record"]["posture"]["classe"] == "ventre"

    asyncio.run(_run())


def test_roi_decision_rule_and_ab_scorer() -> None:
    import sys
    scripts_dir = str(PROJECT_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from score_ab_pose_review import score_ab_reviews

    # Regle exige gain >= 20 pts ET augmentation de mean_pts_ge_030
    assert evaluate_roi_decision_rule(40.0, 65.0, 0.9, 2.5)["roi_becomes_default"] is True
    assert evaluate_roi_decision_rule(40.0, 55.0, 0.9, 2.5)["roi_becomes_default"] is False
    assert evaluate_roi_decision_rule(40.0, 70.0, 2.0, 1.8)["roi_becomes_default"] is False

    key = [{"temps": 5, "A": "full", "B": "roi"}, {"temps": 15, "A": "roi", "B": "full"}]
    ann1 = [
        {"temps": 5, "A": "non", "B": "oui", "posture_vue": "dos"},
        {"temps": 15, "A": "partiel", "B": "non", "posture_vue": "ventre"},
    ]
    ann2 = [
        {"temps": 5, "A": "non", "B": "oui", "posture_vue": "dos"},
        {"temps": 15, "A": "partiel", "B": "non", "posture_vue": "ventre"},
    ]
    j_full = {"records": [
        {"timestamp": 5.0, "pose_valid": True, "pose": {"keypoints_17": [[0.5, 0.5, 0.2]] * 17}, "posture": {"valid": True, "classe": "ventre"}},
        {"timestamp": 15.0, "pose_valid": True, "pose": {"keypoints_17": [[0.5, 0.5, 0.2]] * 17}, "posture": {"valid": True, "classe": "ventre"}},
    ]}
    j_roi = {"records": [
        {"timestamp": 5.0, "pose_valid": True, "pose": {"keypoints_17": [[0.5, 0.5, 0.6]] * 17}, "posture": {"valid": True, "classe": "dos"}},
        {"timestamp": 15.0, "pose_valid": True, "pose": {"keypoints_17": [[0.5, 0.5, 0.6]] * 17}, "posture": {"valid": True, "classe": "ventre"}},
    ]}
    out = score_ab_reviews([ann1, ann2], key, j_full, j_roi)
    assert out["inter_annotator"]["pose_full_kappa"] == 1.0
    assert out["inter_annotator"]["pose_roi_kappa"] == 1.0
    assert out["posture_match_full"]["model_match_pct"] == 50.0
    assert out["posture_match_roi"]["model_match_pct"] == 100.0
    assert out["decision"]["roi_becomes_default"] is True


def test_original_demo5min_journal_sha256_unchanged() -> None:
    import hashlib
    jp = PROJECT_ROOT / "data/demo_5min/journal.json"
    if not jp.is_file():
        pytest.skip("data/demo_5min/journal.json absent")
    h = hashlib.sha256(jp.read_bytes()).hexdigest()
    assert h == "59414b8f2b7b8c6aa855ca11daf078b9bfd274e3c67ad857ab1fdd7a6fa9c13c"
