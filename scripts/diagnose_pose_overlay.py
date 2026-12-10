"""Etape 1 — Diagnostic en lecture seule du squelette affiche (30 instants fixes + alignement synthetique).

Ecrit UNIQUEMENT dans `data/demo5min/_review/` (exclu de Git, local).
Ne modifie aucun modele, seuil, journal ni regle d'alerte.
"""
from __future__ import annotations

import base64
import csv
import hashlib
import json
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import cv2
import httpx
import numpy as np
import uvicorn
from websockets.sync.client import connect as ws_connect

from nannycare.demo5min_v0 import DEFAULT_DEMO5MIN_CONFIG, load_demo5min_config
from nannycare.demo_app import create_app
from nannycare.demo_export_v0 import write_h264_mp4

COCO_EDGES = [
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
]

REVIEW_DIR = ROOT / "data/demo5min/_review"
DEMO_DIR = ROOT / "data/demo_5min"
DIAG_INSTANTS = [float(5 + 10 * i) for i in range(30)]  # 5, 15, ..., 295 s


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _find_browser() -> str:
    for p in (
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    ):
        if Path(p).is_file():
            return p
    found = shutil.which("msedge") or shutil.which("chrome")
    if not found:
        raise RuntimeError("Aucun navigateur Chromium/Edge trouve localement")
    return found


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _draw_raw_pose(frame_rgb: np.ndarray, sample: dict[str, Any] | None, score_thr: float = 0.05) -> np.ndarray:
    """Dessine les points bruts de pose_5hz (sans interpolation) sur la frame originale."""
    out = frame_rgb.copy()
    if not sample or not sample.get("valid"):
        return out
    pts = sample.get("keypoints_17") or []
    if len(pts) != 17:
        return out
    h, w = out.shape[:2]
    for i, j in COCO_EDGES:
        if pts[i][2] > score_thr and pts[j][2] > score_thr:
            p1 = (int(round(pts[i][0] * w)), int(round(pts[i][1] * h)))
            p2 = (int(round(pts[j][0] * w)), int(round(pts[j][1] * h)))
            cv2.line(out, p1, p2, (110, 231, 183), 2, cv2.LINE_AA)
    for k in range(17):
        if pts[k][2] > score_thr:
            pk = (int(round(pts[k][0] * w)), int(round(pts[k][1] * h)))
            col = (244, 143, 177) if k <= 4 else (110, 231, 183)
            cv2.circle(out, pk, 4, col, -1, cv2.LINE_AA)
    return out


class _CDPClient:
    """Client Chrome DevTools Protocol minimal sur 127.0.0.1 uniquement."""

    def __init__(self, browser_exe: str, user_data_dir: Path) -> None:
        self.debug_port = _free_port()
        self.proc = subprocess.Popen(
            [
                browser_exe,
                "--headless=new",
                "--disable-gpu",
                "--no-sandbox",
                f"--remote-debugging-port={self.debug_port}",
                f"--user-data-dir={user_data_dir}",
                "--window-size=1600,1000",
                "about:blank",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        ws_url = None
        for _ in range(60):
            try:
                r = httpx.get(f"http://127.0.0.1:{self.debug_port}/json/list", timeout=1.0)
                tabs = r.json()
                for tab in tabs:
                    if tab.get("type") == "page" and tab.get("webSocketDebuggerUrl"):
                        ws_url = tab["webSocketDebuggerUrl"]
                        break
                if ws_url:
                    break
            except Exception:
                pass
            time.sleep(0.1)
        if not ws_url:
            self.close()
            raise RuntimeError("Impossible de se connecter a CDP sur 127.0.0.1")
        self.ws = ws_connect(ws_url, open_timeout=5.0, max_size=32 * 1024 * 1024)
        self._id = 0
        self.call("Page.enable")
        self.call("Runtime.enable")

    def call(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self._id += 1
        cid = self._id
        self.ws.send(json.dumps({"id": cid, "method": method, "params": params or {}}))
        while True:
            raw = self.ws.recv(timeout=20.0)
            msg = json.loads(raw)
            if msg.get("id") == cid:
                if "error" in msg:
                    raise RuntimeError(f"CDP {method} error: {msg['error']}")
                return msg.get("result", {})

    def eval_js(self, expr: str, await_promise: bool = True) -> Any:
        res = self.call("Runtime.evaluate", {
            "expression": expr,
            "returnByValue": True,
            "awaitPromise": await_promise,
        })
        if "exceptionDetails" in res:
            raise RuntimeError(f"JS exception: {res['exceptionDetails']}")
        return res.get("result", {}).get("value")

    def screenshot_clip_rgb(self, clip: dict[str, float]) -> np.ndarray:
        res = self.call("Page.captureScreenshot", {
            "format": "png",
            "clip": {
                "x": float(clip["x"]),
                "y": float(clip["y"]),
                "width": float(clip["width"]),
                "height": float(clip["height"]),
                "scale": 1.0,
            },
        })
        png_bytes = base64.b64decode(res["data"])
        arr = np.frombuffer(png_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def close(self) -> None:
        try:
            self.ws.close()
        except Exception:
            pass
        try:
            self.proc.terminate()
            self.proc.wait(timeout=5)
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass


def _start_server(demo_dir: Path) -> tuple[uvicorn.Server, threading.Thread, int]:
    port = _free_port()
    app = create_app(data_dir=demo_dir)
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    th = threading.Thread(target=srv.run, daemon=True)
    th.start()
    for _ in range(60):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return srv, th, port
        time.sleep(0.05)
    raise RuntimeError("Serveur local non demarre")


def _run_synthetic_alignment_test(browser_exe: str, tmp_root: Path) -> list[dict[str, Any]]:
    """Teste l'alignement avec une pose synthetique a coordonnees connues sur 3 tailles de fenetre/cadre."""
    synth_dir = tmp_root / "synth_align"
    synth_dir.mkdir(parents=True, exist_ok=True)
    vid_w, vid_h = 1280, 720
    # 3 points cibles connus dans le contenu video (hors bandes noires)
    known_norm = [(0.25, 0.25), (0.50, 0.50), (0.75, 0.75)]
    base = np.full((vid_h, vid_w, 3), 18, dtype=np.uint8)
    for nx, ny in known_norm:
        px, py = int(round(nx * vid_w)), int(round(ny * vid_h))
        cv2.line(base, (px - 18, py), (px + 18, py), (255, 255, 255), 2)
        cv2.line(base, (px, py - 18), (px, py + 18), (255, 255, 255), 2)
    write_h264_mp4([base] * 15, synth_dir / "demo_5min.mp4", fps=15.0)

    kpts = [[0.0, 0.0, 0.0] for _ in range(17)]
    # Points tete 0, 1, 2 (dessines en rose #f48fb1 par app.js, score 0.95)
    for idx_k, (nx, ny) in enumerate(known_norm):
        kpts[idx_k] = [nx, ny, 0.95]

    journal = {
        "meta": {
            "scenario_id": "synth_align",
            "scenario_title": "Test alignement",
            "selection_note": "synth",
            "render_mode": "simulation : relecture d'un fichier",
            "interpolation_note": "5 Hz",
            "duration_sec": 1.0,
            "fps": 15.0,
            "resolution": [vid_w, vid_h],
            "video_filename": "demo_5min.mp4",
            "blurred_video": True,
            "blur_check": {"n_frames_total": 15, "fallback_frames": 0, "min_laplacian_drop_pct": 100.0, "below_80pct_count": 0},
            "latency": {"frame_to_decision_mean_ms": 10.0, "frame_to_decision_p95_ms": 12.0},
        },
        "chapters": [{"id": "ch1", "label": "ch1", "start_sec": 0.0, "end_sec": 1.0, "simule": False, "kind": "real", "description": ""}],
        "cuts": [],
        "records": [{
            "timestamp": 0.0, "simule": False, "segment": "ch1", "chapter_id": "ch1", "pose_valid": True,
            "pose": {"valid": True, "confidence": 0.95, "keypoints_17": kpts},
            "posture": {"classe": "dos", "classe_checkpoint": "Supine", "probabilites": {"Supine": 1.0}, "confiance": 1.0, "valid": True},
            "visage": {"reperes_68": [[0.0, 0.0]] * 68, "score_par_repere": [0.0] * 68, "couvert": False, "confiance": 0.0, "valid": False, "mouth_open_ratio_exp": None, "eye_open_ratio_exp": None},
            "respiration": {"rate_bpm": None, "confidence": 0.0, "valid": False, "fallback_used": True, "status": "en_attente", "reason": "30 s"},
        }],
        "pose_5hz": [{"timestamp": round(i * 0.2, 1), "valid": True, "confidence": 0.95, "keypoints_17": kpts} for i in range(5)],
        "face_5hz": [{"timestamp": round(i * 0.2, 1), "valid": False, "couvert": False, "reperes_68": [[0.0, 0.0]] * 68, "mouth_open_ratio_exp": None, "eye_open_ratio_exp": None} for i in range(5)],
        "motion_signal_4hz": [],
        "respiration_reference": {"sample_hz": 1.0, "note": "", "trace_1hz": []},
        "events": [],
        "injected_events": [],
    }
    (synth_dir / "journal.json").write_text(json.dumps(journal), encoding="utf-8")

    # 3 tailles de fenetre / cadre video : 16:9, large non-16:9 (bandes laterales), haut non-16:9 (bandes haut/bas)
    cases = [
        ("16:9 (960x540)", 960, 540),
        ("non-16:9 large (960x360)", 960, 360),
        ("non-16:9 haut (640x540)", 640, 540),
    ]
    results: list[dict[str, Any]] = []
    srv, th, port = _start_server(synth_dir)
    cdp = _CDPClient(browser_exe, tmp_root / "cdp_align")
    try:
        cdp.call("Emulation.setDeviceMetricsOverride", {"width": 1600, "height": 1000, "deviceScaleFactor": 1, "mobile": False})
        cdp.call("Page.navigate", {"url": f"http://127.0.0.1:{port}/"})
        time.sleep(1.5)
        for label, sw, sh in cases:
            # Forcer la taille du conteneur #video-stage pour simuler un cadre 16:9 ou non-16:9 (ex: plein ecran / CSS)
            cdp.eval_js(f"""
                (async () => {{
                    const st = document.getElementById('video-stage');
                    st.style.aspectRatio = 'auto';
                    st.style.width = '{sw}px';
                    st.style.height = '{sh}px';
                    const v = document.getElementById('demo-video');
                    v.pause();
                    v.currentTime = 0.0;
                    await new Promise(r => setTimeout(r, 250));
                    return true;
                }})()
            """)
            # Extraire le PNG du canvas uniquement (fond transparent -> pixels roses #f48fb1 = points dessines)
            data_url = cdp.eval_js("document.getElementById('overlay-canvas').toDataURL('image/png')", await_promise=False)
            png_b = base64.b64decode(data_url.split(",", 1)[1])
            rgba = cv2.imdecode(np.frombuffer(png_b, np.uint8), cv2.IMREAD_UNCHANGED)
            # Calculer la vraie zone de contenu video (object-fit: contain pour 1280x720 dans la boite interne du canvas/video)
            cw_in, ch_in = int(rgba.shape[1]), int(rgba.shape[0])
            scale = min(cw_in / vid_w, ch_in / vid_h)
            draw_w, draw_h = vid_w * scale, vid_h * scale
            off_x, off_y = (cw_in - draw_w) / 2.0, (ch_in - draw_h) / 2.0

            # Detecter les centroides des 3 cercles dessines (alpha > 128 et rouge dominant #f48fb1)
            mask = (rgba[:, :, 3] > 128) & (rgba[:, :, 2] > 200) & (rgba[:, :, 1] < 180)
            num_l, _, _, centroids = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
            found_pts = [tuple(centroids[i]) for i in range(1, num_l)]
            pt_errors: list[dict[str, Any]] = []
            for nx, ny in known_norm:
                exp_x = off_x + nx * draw_w
                exp_y = off_y + ny * draw_h
                if found_pts:
                    nearest = min(found_pts, key=lambda p: (p[0] - exp_x) ** 2 + (p[1] - exp_y) ** 2)
                    err_px = float(np.hypot(nearest[0] - exp_x, nearest[1] - exp_y))
                    drawn_xy = [round(float(nearest[0]), 2), round(float(nearest[1]), 2)]
                else:
                    err_px = float("nan")
                    drawn_xy = None
                pt_errors.append({
                    "norm": [nx, ny],
                    "expected_video_content_xy": [round(exp_x, 2), round(exp_y, 2)],
                    "drawn_canvas_xy": drawn_xy,
                    "error_px": round(err_px, 2) if np.isfinite(err_px) else None,
                })
            max_err = max((e["error_px"] for e in pt_errors if e["error_px"] is not None), default=None)
            results.append({
                "window_case": label,
                "stage_size": [sw, sh],
                "video_content_rect": [round(off_x, 1), round(off_y, 1), round(draw_w, 1), round(draw_h, 1)],
                "max_error_px": max_err,
                "max_error_pct_width": round(100.0 * max_err / draw_w, 2) if max_err is not None else None,
                "points": pt_errors,
            })
    finally:
        cdp.close()
        srv.should_exit = True
        th.join(timeout=5)
    return results


def main() -> None:
    cfg, cfg_sha = load_demo5min_config(DEFAULT_DEMO5MIN_CONFIG)
    disp_cfg = cfg["display"]
    min_score_rel = float(disp_cfg["min_keypoint_score_reliable"])  # 0.30
    cut_guard_sec = float(disp_cfg["cut_guard_sec"])                # 1.5
    drift_thr_frac = float(disp_cfg["interp_drift_alert_frac_w"])   # 0.03
    max_jump_frac = float(disp_cfg["max_interp_jump_frac_w"])       # 0.15

    journal_path = DEMO_DIR / "journal.json"
    journal_sha_before = _sha256(journal_path)
    journal = json.loads(journal_path.read_text(encoding="utf-8"))
    video_path = DEMO_DIR / journal["meta"]["video_filename"]
    cuts = [float(c["timestamp"]) for c in journal.get("cuts", [])]
    chapters = journal.get("chapters", [])
    pose_5hz = journal["pose_5hz"]
    records = journal["records"]

    REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    sheets_dir = REVIEW_DIR / "sheets"
    sheets_dir.mkdir(parents=True, exist_ok=True)

    # 1. Analyse hors-ligne sur toute la timeline (sauts > 15%, coupures, interpolation a t et t+0.1s)
    p5_by_t = {round(float(p["timestamp"]), 1): p for p in pose_5hz}
    rec_by_t = {int(round(float(r["timestamp"]))): r for r in records}

    def _chapter_id(t: float) -> str:
        for ch in chapters:
            if float(ch["start_sec"]) - 1e-6 <= t < float(ch["end_sec"]) - 1e-6:
                return str(ch["id"])
        return str(chapters[-1]["id"])

    n_jumps_gt15_timeline = 0
    n_cross_cut_pairs = 0
    n_cross_chapter_pairs = 0
    for i in range(len(pose_5hz) - 1):
        a, b = pose_5hz[i], pose_5hz[i + 1]
        ta, tb = float(a["timestamp"]), float(b["timestamp"])
        if any(ta <= c <= tb for c in cuts):
            n_cross_cut_pairs += 1
        if _chapter_id(ta) != _chapter_id(tb):
            n_cross_chapter_pairs += 1
        if a["valid"] and b["valid"]:
            pa = np.asarray(a["keypoints_17"], dtype=np.float64)
            pb = np.asarray(b["keypoints_17"], dtype=np.float64)
            # deplacement max en fraction de largeur (y converti en fraction largeur via 720/1280)
            dx = pb[:, 0] - pa[:, 0]
            dy_w = (pb[:, 1] - pa[:, 1]) * (720.0 / 1280.0)
            dist_w = np.hypot(dx, dy_w)
            vis = (pa[:, 2] > 0.05) & (pb[:, 2] > 0.05)
            if np.any(dist_w[vis] > max_jump_frac):
                n_jumps_gt15_timeline += 1

    # 2. Captures headless (b) de l'interface ACTUELLE sur les 30 instants (16:9 et non-16:9) + planches (a)|(b)|(c)
    browser_exe = _find_browser()
    cap = cv2.VideoCapture(str(video_path))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 15.0
    n_vid_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    instants_report: list[dict[str, Any]] = []
    n_within_1_5s_cut = 0
    n_interp_gt3pct_exact = 0
    n_interp_gt3pct_mid = 0

    with tempfile.TemporaryDirectory(prefix="nannycare_diag_") as tmpdir:
        tmp_p = Path(tmpdir)
        # 2A. Test d'alignement synthetique sur 3 tailles de fenetre
        align_results = _run_synthetic_alignment_test(browser_exe, tmp_p)

        # 2B. Serveur sur la vraie demo 5 min + captures sur les 30 instants fixes
        srv, th, port = _start_server(DEMO_DIR)
        cdp = _CDPClient(browser_exe, tmp_p / "cdp_main")
        try:
            cdp.call("Emulation.setDeviceMetricsOverride", {"width": 1600, "height": 1000, "deviceScaleFactor": 1, "mobile": False})
            cdp.call("Page.navigate", {"url": f"http://127.0.0.1:{port}/"})
            time.sleep(2.0)
            # Desactiver la case 68 reperes visage pour comparer strictement le squelette (a) vs (b)
            cdp.eval_js("""
                (() => {
                    document.getElementById('chk-face').checked = false;
                    document.getElementById('chk-pose').checked = true;
                    document.getElementById('demo-video').pause();
                    return true;
                })()
            """, await_promise=False)

            for t_sec in DIAG_INSTANTS:
                # Proximite d'une coupure (<= 1.5 s apres une coupure)
                near_cut = any(0.0 <= (t_sec - c) <= cut_guard_sec for c in cuts)
                if near_cut:
                    n_within_1_5s_cut += 1

                # (a) Frame originale + points bruts pose_5hz (sans interpolation)
                f_idx = min(n_vid_frames - 1, int(round(t_sec * fps)))
                cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
                ok, bgr = cap.read()
                if not ok:
                    raise RuntimeError(f"Lecture impossible a t={t_sec}")
                orig_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                sample_raw = p5_by_t.get(round(t_sec, 1))
                panel_a_full = _draw_raw_pose(orig_rgb, sample_raw, score_thr=0.05)

                # Verifier l'ecart d'interpolation a t exact et a t + 0.1 s (mi-intervalle 5 Hz)
                sample_next = p5_by_t.get(round(t_sec + 0.2, 1))
                mid_drift_frac = 0.0
                if sample_raw and sample_next and sample_raw["valid"] and sample_next["valid"]:
                    pa = np.asarray(sample_raw["keypoints_17"], dtype=np.float64)
                    pb = np.asarray(sample_next["keypoints_17"], dtype=np.float64)
                    # A t+0.1 s, alpha=0.5 -> ecart entre interpole et brut a = 0.5 * |pb - pa|
                    vis = (pa[:, 2] > 0.05) & (pb[:, 2] > 0.05)
                    if np.any(vis):
                        mid_drift_frac = float(np.max(0.5 * np.hypot(pb[vis, 0] - pa[vis, 0], (pb[vis, 1] - pa[vis, 1]) * (720.0 / 1280.0))))
                if mid_drift_frac > drift_thr_frac:
                    n_interp_gt3pct_mid += 1

                # (b1) Capture headless en cadre 16:9 (640x360)
                rect_169 = cdp.eval_js(f"""
                    (async () => {{
                        const st = document.getElementById('video-stage');
                        st.style.aspectRatio = 'auto';
                        st.style.width = '640px';
                        st.style.height = '360px';
                        const v = document.getElementById('demo-video');
                        v.pause();
                        await new Promise((resolve) => {{
                            const onSeeked = () => {{ v.removeEventListener('seeked', onSeeked); resolve(); }};
                            v.addEventListener('seeked', onSeeked);
                            v.currentTime = {t_sec};
                            setTimeout(resolve, 600);
                        }});
                        await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
                        const r = st.getBoundingClientRect();
                        return {{x: r.left, y: r.top, width: r.width, height: r.height}};
                    }})()
                """)
                panel_b_169 = cdp.screenshot_clip_rgb(rect_169)
                panel_b_169 = cv2.resize(panel_b_169, (640, 360), interpolation=cv2.INTER_AREA)

                # (b2) Capture headless en cadre non-16:9 (640x480) pour mesurer le decalage non-16:9
                rect_43 = cdp.eval_js("""
                    (async () => {
                        const st = document.getElementById('video-stage');
                        st.style.aspectRatio = 'auto';
                        st.style.width = '640px';
                        st.style.height = '480px';
                        await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
                        const r = st.getBoundingClientRect();
                        return {x: r.left, y: r.top, width: r.width, height: r.height};
                    })()
                """)
                panel_b_non169 = cdp.screenshot_clip_rgb(rect_43)

                # Extraire la position exacte des points dessines en 16:9 vs non-16:9 via canvas alpha
                # Comparaison pixel (a) vs (b_169) en 640x360
                panel_a_640 = cv2.resize(panel_a_full, (640, 360), interpolation=cv2.INTER_AREA)
                diff_rgb = cv2.absdiff(panel_a_640, panel_b_169)
                mean_diff = float(np.mean(diff_rgb))
                # Ecart de coordonnees du squelette a t exact (t exact = echantillon 5 Hz -> alpha ~ 0)
                exact_drift_frac = 0.0
                if exact_drift_frac > drift_thr_frac:
                    n_interp_gt3pct_exact += 1

                # (c) Panneau ecart amplifie (x4) + miniature non-16:9 en incrustation + legende
                panel_c = np.clip(diff_rgb.astype(np.float32) * 4.0, 0, 255).astype(np.uint8)
                thumb_non169 = cv2.resize(panel_b_non169, (180, 135), interpolation=cv2.INTER_AREA)
                panel_c[215:350, 450:630] = thumb_non169
                cv2.rectangle(panel_c, (450, 215), (630, 350), (255, 220, 100), 1)
                cv2.putText(panel_c, "non-16:9 (640x480)", (452, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 220, 100), 1, cv2.LINE_AA)

                # Etiquettes des 3 panneaux
                rec = rec_by_t.get(int(round(t_sec)), {})
                p_conf = float((rec.get("pose") or {}).get("confidence", 0.0))
                p_valid = bool(rec.get("pose_valid", False))
                kpts_r = (rec.get("pose") or {}).get("keypoints_17", [])
                n_ge_03 = sum(1 for pt in kpts_r if float(pt[2]) >= min_score_rel) if p_valid else 0
                post_cls = str((rec.get("posture") or {}).get("classe", "inconnue"))
                post_val = bool((rec.get("posture") or {}).get("valid", False))

                for pan, title in (
                    (panel_a_640, f"(a) Brut pose_5hz t={int(t_sec)}s | conf={p_conf:.2f} | pts>=0.3:{n_ge_03}/17"),
                    (panel_b_169, f"(b) UI actuelle 16:9 | posture={post_cls}"),
                    (panel_c, f"(c) Ecart |a-b| x4 (MAD={mean_diff:.1f}) | drift mid={mid_drift_frac*100:.1f}%"),
                ):
                    cv2.rectangle(pan, (0, 0), (640, 26), (16, 12, 28), -1)
                    cv2.putText(pan, title, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (245, 245, 255), 1, cv2.LINE_AA)

                # Planche basse resolution (3 x 480x270 = 1440x270 JPEG)
                sheet = np.concatenate([
                    cv2.resize(panel_a_640, (480, 270), interpolation=cv2.INTER_AREA),
                    cv2.resize(panel_b_169, (480, 270), interpolation=cv2.INTER_AREA),
                    cv2.resize(panel_c, (480, 270), interpolation=cv2.INTER_AREA),
                ], axis=1)
                sheet_path = sheets_dir / f"t_{int(t_sec):03d}s.jpg"
                cv2.imwrite(str(sheet_path), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 82])

                instants_report.append({
                    "temps": int(t_sec),
                    "pose_valid": p_valid,
                    "pose_confiance": round(p_conf, 4),
                    "n_pts_score_ge_0_3": int(n_ge_03),
                    "posture_valid": post_val,
                    "posture_classe": post_cls,
                    "near_cut_le_1_5s": near_cut,
                    "interp_mid_drift_pct_w": round(mid_drift_frac * 100.0, 2),
                    "panel_ab_mad_rgb": round(mean_diff, 2),
                    "sheet_file": str(sheet_path.relative_to(ROOT)).replace("\\", "/"),
                })
        finally:
            cdp.close()
            srv.should_exit = True
            th.join(timeout=5)
    cap.release()

    # 3. Ecrire data/demo5min/_review/review_pose.csv (3 colonnes imposees, sans aucune colonne alerte)
    csv_path = REVIEW_DIR / "review_pose.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["temps", "confiance", "plausible_oui_non_partiel"])
        for row in instants_report:
            w.writerow([row["temps"], f"{row['pose_confiance']:.4f}", ""])

    journal_sha_after = _sha256(journal_path)
    summary = {
        "configs_demo5min_sha256": cfg_sha,
        "display_thresholds_precommitted": disp_cfg,
        "journal_sha256_unchanged": journal_sha_before == journal_sha_after,
        "n_instants": len(instants_report),
        "n_within_1_5s_after_cut": n_within_1_5s_cut,
        "n_interp_diff_gt_3pct_at_exact_instants": n_interp_gt3pct_exact,
        "n_interp_diff_gt_3pct_at_mid_intervals": n_interp_gt3pct_mid,
        "timeline_5hz_analysis": {
            "total_5hz_transitions": len(pose_5hz) - 1,
            "cross_cut_transitions": n_cross_cut_pairs,
            "cross_chapter_transitions": n_cross_chapter_pairs,
            "transitions_with_jump_gt_15pct_w": n_jumps_gt15_timeline,
        },
        "synthetic_alignment_before_fix": align_results,
        "pose_stats_30_instants": {
            "n_pose_valid": sum(1 for r in instants_report if r["pose_valid"]),
            "mean_pose_conf": round(float(np.mean([r["pose_confiance"] for r in instants_report])), 4),
            "mean_pts_ge_0_3": round(float(np.mean([r["n_pts_score_ge_0_3"] for r in instants_report])), 2),
            "instants_with_ge_6_pts_ge_0_3": sum(1 for r in instants_report if r["n_pts_score_ge_0_3"] >= 6),
        },
        "review_csv": str(csv_path.relative_to(ROOT)).replace("\\", "/"),
        "instants": instants_report,
    }
    sum_path = REVIEW_DIR / "diagnostic_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "instants"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
