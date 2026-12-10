"""Point d'entree unique pour lancer l'application web locale NANNYCARE (127.0.0.1 uniquement).

Usage :
    python scripts/run_demo_app.py
    python scripts/run_demo_app.py --port 8765 --data-dir data/demo_5min
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import uvicorn

from nannycare.demo_app import create_app

LOOPBACK_ONLY_HOST = "127.0.0.1"


def main() -> None:
    ap = argparse.ArgumentParser(description="Lance l'application web locale NANNYCARE (127.0.0.1 uniquement).")
    ap.add_argument("--port", type=int, default=8765, help="Port TCP local sur 127.0.0.1 (defaut: 8765).")
    ap.add_argument(
        "--data-dir",
        type=str,
        default=str(ROOT / "data/demo_5min"),
        help="Dossier contenant la video et journal.json (defaut: data/demo_5min).",
    )
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    if not data_dir.is_dir():
        print(f"Erreur : dossier introuvable : {data_dir}", file=sys.stderr)
        sys.exit(1)

    app = create_app(data_dir=data_dir)
    print(f"NANNYCARE — Serveur local demarre sur http://{LOOPBACK_ONLY_HOST}:{args.port}/")
    print(f"Dossier de demonstration : {data_dir.resolve()}")
    print("Mode : relecture synchronisee du journal par WebSocket (horloge = video), aucun appel reseau.")
    uvicorn.run(app, host=LOOPBACK_ONLY_HOST, port=int(args.port), log_level="info")


if __name__ == "__main__":
    main()
