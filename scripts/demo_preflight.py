"""Verification pre-vol (Phase 6) avant l'enregistrement de la demonstration 5 minutes.

Controle :
- presence des fichiers requis et empreintes SHA-256 (poids par defaut + configs) ;
- duree exacte (300 s), resolution (1280x720), 15 fps, codec H.264, 0 piste audio ;
- journal 1 Hz (300 records), pose/visage 5 Hz (1500), coordonnees dans [0, 1], pose_valid ;
- statut du floutage (baisse Laplacien >= 80 % si floute, ou mention explicite NON_FLOUTE local) ;
- egalite stricte events == recalcul alerts_v0 ;
- disponibilite GPU (informationnelle), port libre sur 127.0.0.1, zero ecoute hors 127.0.0.1,
  zero URL externe (CDN/police) dans les fichiers statiques de l'application web.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import socket
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import torch

from nannycare.alerts_v0 import DEFAULT_ALERTS_CONFIG, load_alerts_v0_config
from nannycare.demo5min_v0 import DEFAULT_DEMO5MIN_CONFIG, load_demo5min_config, verify_demo5min_outputs
from nannycare.demo_app.server import MANIFEST_PATH, STATIC_DIR, _resolve_journal_path, _resolve_video_path
from nannycare.models.respiration_v1 import DEFAULT_RESPIRATION_CONFIG, load_respiration_v1_config


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _is_loopback_port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", int(port))) != 0


def run_preflight(data_dir: Path, port: int = 8765, expected_dur: float = 300.0) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []

    # 1. Presence & SHA-256 des poids par defaut et configs
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    default_ids = {"fidip_mobile", "posture_2d", "infanface_r90jt"}
    weights_checked: dict[str, bool] = {}
    for item in manifest.get("poids", []):
        if item["id"] in default_ids:
            p = ROOT / item["chemin"]
            if not p.is_file():
                errors.append(f"Poids par defaut manquant : {item['chemin']}")
                weights_checked[item["id"]] = False
            else:
                ok_sha = _sha256_file(p) == item["sha256"]
                weights_checked[item["id"]] = ok_sha
                if not ok_sha:
                    errors.append(f"SHA-256 invalide pour {item['chemin']}")

    _, demo_cfg_sha = load_demo5min_config(DEFAULT_DEMO5MIN_CONFIG)
    _, resp_sha = load_respiration_v1_config(DEFAULT_RESPIRATION_CONFIG)
    _, alerts_sha = load_alerts_v0_config(DEFAULT_ALERTS_CONFIG)

    # 2. Presence et verification video + journal
    journal_path = _resolve_journal_path(data_dir)
    journal = json.loads(journal_path.read_text(encoding="utf-8"))
    video_path = _resolve_video_path(data_dir, journal)
    meta = journal.get("meta") or {}

    if meta.get("demo_config_sha256") != demo_cfg_sha:
        warnings.append("demo_config_sha256 du journal differe de configs/demo5min.yaml actuel")
    if meta.get("respiration_config_sha256") != resp_sha:
        errors.append("respiration_config_sha256 du journal != configs/respiration_v1.yaml")
    if meta.get("alerts_config_sha256") != alerts_sha:
        errors.append("alerts_config_sha256 du journal != configs/alerts_v0.yaml")

    vcheck = verify_demo5min_outputs(
        video_path=video_path,
        journal_path=journal_path,
        expected_duration_sec=expected_dur,
        expected_w=1280,
        expected_h=720,
        expected_fps=15.0,
    )
    errors.extend(vcheck["errors"])
    warnings.extend(vcheck["warnings"])

    # Statut flou explicite
    blurred = bool(meta.get("blurred_video", True))
    if not blurred:
        if "_NON_FLOUTE" not in video_path.name:
            errors.append("Video non floutee non nommee *_NON_FLOUTE.mp4")
        warnings.append("Video NON FLOUTEE (usage strictement local demande par l'utilisateur ; ne pas diffuser publiquement)")
    else:
        bc = meta.get("blur_check") or {}
        if bc.get("min_laplacian_drop_pct") is None or float(bc["min_laplacian_drop_pct"]) < 80.0:
            errors.append(f"Chute Laplacien flou insuffisante : {bc}")

    # 3. GPU & port libre sur 127.0.0.1
    gpu_ok = bool(torch.cuda.is_available())
    gpu_name = torch.cuda.get_device_name(0) if gpu_ok else None
    port_free = _is_loopback_port_free(port)
    if not port_free:
        warnings.append(f"Port 127.0.0.1:{port} deja occupe")

    # 4. Politique reseau : 127.0.0.1 uniquement et zero URL externe dans static/
    run_app_txt = (ROOT / "scripts/run_demo_app.py").read_text(encoding="utf-8")
    loopback_only = 'LOOPBACK_ONLY_HOST = "127.0.0.1"' in run_app_txt and "0.0.0.0" not in run_app_txt
    if not loopback_only:
        errors.append("scripts/run_demo_app.py ne garantit pas l'ecoute 127.0.0.1 uniquement")

    ext_urls: list[str] = []
    for sf in sorted(STATIC_DIR.glob("*")):
        if sf.is_file():
            txt = sf.read_text(encoding="utf-8")
            for m in re.findall(r"https?://[^\s'\"<>]+", txt):
                ext_urls.append(f"{sf.name}: {m}")
    if ext_urls:
        errors.append(f"URL(s) externe(s) detectee(s) dans static/: {ext_urls}")

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "weights_sha256_ok": weights_checked,
        "video_check": vcheck["video_check"],
        "journal_check": vcheck["journal_check"],
        "blurred_video": blurred,
        "blur_check": vcheck["blur_check"],
        "gpu_available": gpu_ok,
        "gpu_name": gpu_name,
        "loopback_only_verified": loopback_only,
        "port_127_0_0_1_free": port_free,
        "port": port,
        "external_urls_in_static": ext_urls,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Verification pre-vol de la demonstration 5 minutes NANNYCARE.")
    ap.add_argument("--data-dir", type=str, default=str(ROOT / "data/demo_5min"))
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--expected-dur", type=float, default=300.0)
    args = ap.parse_args()

    res = run_preflight(Path(args.data_dir), port=args.port, expected_dur=args.expected_dur)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    if not res["ok"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
