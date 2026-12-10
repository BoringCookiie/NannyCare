"""Etape 1 - Audit : inventaire et lisibilite des fichiers, statistiques de base."""
from __future__ import annotations

import numpy as np

from ..data.hdf5_io import read_resp_hdf5
from ..data.index import discover_recordings
from ..data.masks import load_mask, mask_status
from ..data.video_io import probe_video_metadata
from .common import save_report


def _audit_hdf5(path, keys, opts):
    out = {"ok": False, "error": None, "n_samples": None, "fs_hz": None, "nan_ratio": None, "duration_sec": None}
    if path is None:
        out["error"] = "fichier absent"
        return out
    try:
        r = read_resp_hdf5(path, keys, **opts)
        sig = r["signal"]
        out.update(ok=True, n_samples=int(sig.size), fs_hz=r["fs_hz"],
                   nan_ratio=float((~np.isfinite(sig)).mean()),
                   duration_sec=float(r["timestamps"][-1] - r["timestamps"][0] + 1.0 / r["fs_hz"]))
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {e}"
    return out


def run_audit(cfg: dict, contract: dict, reports: dict) -> dict:
    recs = discover_recordings(cfg)
    keys = cfg["dataset"]["hdf5"]
    mcfg = cfg["dataset"]["mask"]
    probes: dict = {}

    def probe(path):
        if path not in probes:
            probes[path] = probe_video_metadata(path)
        return probes[path]

    records = []
    for r in recs:
        entry = {"recording_id": r["recording_id"], "subject_id": r["subject_id"],
                 "paths": {k: r[k] for k in ("rgb", "ir", "hdf5", "mask", "annotations")}}
        for m in ("rgb", "ir"):
            entry[m] = probe(r[m]) if r[m] else {"readable": False, "error": "fichier absent"}
        vdur = next((entry[m]["duration_sec"] for m in ("ir", "rgb") if entry[m].get("readable")), None)
        entry["hdf5_read_opts"] = {"default_fs_hz": r.get("hdf5_fs_hz"), "fallback_duration_sec": vdur}
        entry["hdf5"] = _audit_hdf5(r["hdf5"], keys, entry["hdf5_read_opts"])
        try:
            entry["mask_status"] = mask_status(load_mask(r["mask"], mcfg["format"]))
        except Exception as e:
            entry["mask_status"] = "invalid"
            entry["mask_error"] = str(e)
        entry["annotations_present"] = r["annotations"] is not None
        records.append(entry)
    per_subject = {}
    for e in records:
        per_subject[e["subject_id"]] = per_subject.get(e["subject_id"], 0) + 1
    fps_vals = sorted({round(e[m]["fps"], 3) for e in records for m in ("rgb", "ir") if e[m].get("fps")})
    res_vals = sorted({f"{e[m]['height']}x{e[m]['width']}" for e in records for m in ("rgb", "ir") if e[m].get("height")})
    fs_vals = sorted({round(e["hdf5"]["fs_hz"], 3) for e in records if e["hdf5"]["ok"]})
    vis = {}
    for e in records:
        if e["ir"].get("visual_modality"):
            vis[e["ir"]["visual_modality"]] = vis.get(e["ir"]["visual_modality"], 0) + 1
    report = {
        "step": "audit",
        "n_recordings": len(records),
        "n_subjects": len(per_subject),
        "recordings_per_subject": per_subject,
        "observed": {"video_fps": fps_vals, "video_resolution": res_vals, "resp_fs_hz": fs_vals,
                     "visual_modality_counts": vis},
        "n_unreadable_video": int(sum(not e[m]["readable"] for e in records for m in ("rgb", "ir"))),
        "n_hdf5_failed": int(sum(not e["hdf5"]["ok"] for e in records)),
        "n_mask_missing": int(sum(e["mask_status"] == "missing_fallback" for e in records)),
        "records": records,
    }
    save_report(cfg, "audit", report)
    return report
