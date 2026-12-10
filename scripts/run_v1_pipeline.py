"""Point d'entree CLI v1 : prend une video, produit un JSON horodate (posture, visage, respiration).

Pas de fusion ni de seuils d'alerte dans ce script (voir `docs/interfaces_v1.md`).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from nannycare.pipeline_v1 import NannycareV1Pipeline


def main() -> None:
    ap = argparse.ArgumentParser(description="Pipeline NANNYCARE v1 (posture + visage + respiration) -> JSON horodate.")
    ap.add_argument("--video", type=str, required=True, help="Chemin vers la video d'entree (.mp4/.avi).")
    ap.add_argument("--output", type=str, required=True, help="Chemin du fichier JSON de sortie.")
    ap.add_argument("--pose-variant", choices=["mobile", "hrnet"], default="mobile", help="Variante FiDIP (defaut: mobile).")
    ap.add_argument("--pose-flip", action="store_true", help="Activer flip-test sur FiDIP (plus lent).")
    ap.add_argument("--resp-backend", choices=["spectral_old_band", "deepphys"], default="spectral_old_band")
    ap.add_argument(
        "--resp-roi-mode",
        choices=["central_50pct", "pose_body_unvalidated"],
        default="central_50pct",
        help="ROI respiration : 'central_50pct' par defaut (evalue en LOGO) ou 'pose_body_unvalidated' (option explicite non validee en LOGO).",
    )
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("--sample-hz", type=float, default=1.0, help="Frequence d'analyse posture/visage (Hz).")
    ap.add_argument("--resp-window-sec", type=float, default=30.0, help="Duree fenetre respiratoire (s).")
    ap.add_argument("--resp-stride-sec", type=float, default=5.0, help="Pas entre fenetres respiratoires (s).")
    ap.add_argument("--max-sec", type=float, default=None, help="Limiter la duree traitee (s).")
    args = ap.parse_args()

    dev = None if args.device == "auto" else args.device
    pipe = NannycareV1Pipeline(
        pose_variant=args.pose_variant,
        pose_flip_test=args.pose_flip,
        resp_backend=args.resp_backend,
        resp_roi_mode=args.resp_roi_mode,
        device=dev,
    )
    res = pipe.run_video(
        video_path=args.video,
        sample_hz=args.sample_hz,
        resp_window_sec=args.resp_window_sec,
        resp_stride_sec=args.resp_stride_sec,
        max_sec=args.max_sec,
    )
    out_p = Path(args.output)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"JSON horodate ecrit : {out_p} ({len(res['records'])} enregistrements, device={res['device']})")
    print("Latences machine de developpement (NON cible embarquee) :")
    for k, v in res["latency_dev_machine_ms"].items():
        if isinstance(v, dict):
            print(f"  {k:28s} : mean={v['mean_ms']} ms | p50={v['p50_ms']} ms | p95={v['p95_ms']} ms (n={v['n']})")


if __name__ == "__main__":
    main()
