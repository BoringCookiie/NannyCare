"""Smoke-test & benchmark rapide de l'adaptateur AIR-400 DeepPhys sur RTX 3060.

ATTENTION HONNETETE PROTOCOLE :
Le checkpoint officiel `DeepPhys_Deep_Body_best.pth` a ete entraine par les auteurs
sur le dataset AIR-400. Ce script verifie uniquement le bon fonctionnement technique,
la latence GPU/CPU et la conformite des payloads Pole 3 (il NE constitue PAS une
evaluation sans fuite sur AIR-400).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from nannycare.models.air400_deepphys import Air400DeepPhysAdapter, _read_video_rgb
from nannycare.signal_utils import clip_resp_rate_from_peaks, detect_breath_peaks


def _gt_bpm_from_hdf5(hdf5_path: Path, fps: float, is_air400: bool, max_sec: float | None) -> float:
    with h5py.File(hdf5_path, "r") as f:
        sig = np.asarray(f["respiration"][:], dtype=np.float64).reshape(-1)
    fs_gt = 10.0 if is_air400 else float(fps)
    if max_sec is not None:
        sig = sig[: int(round(max_sec * fs_gt))]
    peaks = detect_breath_peaks(sig, fs_hz=fs_gt)
    return float(clip_resp_rate_from_peaks(peaks))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-sec", type=float, default=30.0, help="Duree max par video (s) pour le smoke-test.")
    args = parser.parse_args()

    samples = [
        (
            "AIR_125_S05_001",
            "AIR125_S05",
            ROOT / "data/air_raw/AIR_125/S05/001.mp4",
            ROOT / "data/air_raw/AIR_125/S05/001.hdf5",
            False,
        ),
        (
            "AIR_400_S01_1",
            "AIR400_S01",
            ROOT / "data/air_raw/AIR_400/S01/1.mp4",
            ROOT / "data/air_raw/AIR_400/S01/out/1.hdf5",
            True,
        ),
        (
            "AIR_400_S06_1",
            "AIR400_S06",
            ROOT / "data/air_raw/AIR_400/S06/1.mp4",
            ROOT / "data/air_raw/AIR_400/S06/out/1.hdf5",
            True,
        ),
    ]

    adapter = Air400DeepPhysAdapter()
    print(f"Adapter ready on device={adapter.device}, checkpoint={adapter.checkpoint_path.name}")

    rows = []
    for rec_id, subj_id, mp4, h5, is_air400 in samples:
        frames_rgb, fps = _read_video_rgb(mp4)
        if args.max_sec is not None:
            frames_rgb = frames_rgb[: int(round(args.max_sec * fps))]
        out = adapter.predict_frames(
            frames_rgb=frames_rgb,
            fps=fps,
            recording_id=rec_id,
            subject_id=subj_id,
            window_sec=min(30.0, args.max_sec or 30.0),
            stride_sec=5.0,
        )
        gt_bpm = _gt_bpm_from_hdf5(h5, fps=out["fps"], is_air400=is_air400, max_sec=args.max_sec)
        err = abs(out["resp_rate_bpm"] - gt_bpm) if np.isfinite(gt_bpm) else float("nan")
        lat = out["latency_ms"]
        row = {
            "recording_id": rec_id,
            "subject_id": subj_id,
            "fps": out["fps"],
            "num_frames": out["num_frames"],
            "duration_sec": round(out["duration_sec"], 2),
            "gt_bpm_peaks_ibi": round(gt_bpm, 2),
            "pred_bpm_official_fft": round(out["official_rr_bpm"], 2),
            "pred_bpm_refined": round(out["resp_rate_bpm"], 2),
            "abs_err_bpm": round(err, 2),
            "resp_confidence": round(out["resp_confidence"], 3),
            "roi_source": out["roi_source"],
            "roi_box_320x180": [round(v, 1) for v in out["roi_box_320x180"]],
            "n_pole3_payloads": len(out["pole3_payloads"]),
            "latency_ms": {k: round(v, 2) for k, v in lat.items()},
            "sample_payload": out["pole3_payloads"][0],
        }
        rows.append(row)
        print(
            f"{rec_id:16s} | GT={gt_bpm:5.2f} | Pred={out['resp_rate_bpm']:5.2f} "
            f"(err={err:4.2f}) | conf={out['resp_confidence']:.3f} | "
            f"ROI={lat['roi_ms']:.0f}ms Flow={lat['optical_flow_ms']:.0f}ms "
            f"DeepPhys={lat['deepphys_forward_ms']:.1f}ms | payloads={len(out['pole3_payloads'])}"
        )

    out_path = ROOT / "artifacts_air/metrics/air400_deepphys_smoke_test.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "warning": "Checkpoint pre-entraine sur AIR-400 : test technique/latence uniquement, pas une evaluation sans fuite.",
                "device": adapter.device,
                "max_sec": args.max_sec,
                "results": rows,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"Saved smoke test report to {out_path}")


if __name__ == "__main__":
    main()
