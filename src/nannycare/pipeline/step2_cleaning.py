"""Etape 2 - Nettoyage : rejet des enregistrements invalides, nettoyage du signal HDF5."""
from __future__ import annotations

import numpy as np

from ..config import processed_dir
from ..contract import spec_from_contract
from ..data.hdf5_io import read_resp_hdf5
from ..signal_utils import clean_resp_signal
from .common import required_modalities, save_report


def run_cleaning(cfg: dict, contract: dict, reports: dict) -> dict:
    spec = spec_from_contract(contract)
    ccfg = cfg["cleaning"]
    keys = cfg["dataset"]["hdf5"]
    audit = reports["audit"]
    out_dir = processed_dir(cfg) / "cleaned_hdf5"
    out_dir.mkdir(parents=True, exist_ok=True)
    accepted, rejected = [], []
    for e in audit["records"]:
        reasons = []
        for m in required_modalities(spec.modality):
            if not e[m].get("readable"):
                reasons.append(f"video {m} illisible/absente")
        if not e["hdf5"]["ok"]:
            reasons.append(f"hdf5: {e['hdf5']['error']}")
        if e["mask_status"] == "invalid":
            reasons.append("masque invalide")
        src_mod = required_modalities(spec.modality)[0]
        vdur = e[src_mod].get("duration_sec")
        rdur = e["hdf5"].get("duration_sec")
        if not reasons and min(vdur, rdur) < spec.window_sec:
            reasons.append(f"duree {min(vdur, rdur):.2f}s < fenetre {spec.window_sec}s")
        info = None
        if not reasons:
            r = read_resp_hdf5(e["paths"]["hdf5"], keys, **e["hdf5_read_opts"])
            cleaned, info = clean_resp_signal(r["signal"], ccfg["max_nan_ratio"], ccfg["min_signal_std"])
            if cleaned is None:
                reasons.append(f"signal: {info['reason']}")
            else:
                # re-echantillonnage sur grille uniforme (identite si deja uniforme)
                t0, fs = float(r["timestamps"][0]), r["fs_hz"]
                grid = t0 + np.arange(cleaned.size) / fs
                cleaned = np.interp(grid, r["timestamps"], cleaned)
                path = out_dir / f"{e['recording_id']}.npz"
                np.savez(path, signal=cleaned, fs_hz=fs, t0=t0)
        if reasons:
            rejected.append({"recording_id": e["recording_id"], "subject_id": e["subject_id"], "reasons": reasons})
        else:
            accepted.append({
                "recording_id": e["recording_id"], "subject_id": e["subject_id"], "paths": e["paths"],
                "video_fps": e[src_mod]["fps"], "video_duration_sec": vdur, "resp_duration_sec": rdur,
                "resp_fs_hz": r["fs_hz"], "nan_ratio": info["nan_ratio"], "mask_status": e["mask_status"],
                "cleaned_path": str(out_dir / f"{e['recording_id']}.npz"),
            })
    report = {
        "step": "cleaning", "n_input": len(audit["records"]), "n_accepted": len(accepted),
        "n_rejected": len(rejected), "n_signals_interpolated": int(sum(a["nan_ratio"] > 0 for a in accepted)),
        "n_subjects_kept": len({a["subject_id"] for a in accepted}),
        "accepted": accepted, "rejected": rejected,
    }
    save_report(cfg, "cleaning", report)
    return report
