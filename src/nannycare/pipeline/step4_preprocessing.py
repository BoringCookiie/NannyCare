"""Etape 4 - Pretraitement : masques, redimensionnement, fenetrage, cibles par fenetre."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import processed_dir
from ..contract import spec_from_contract
from ..data.masks import load_mask, make_frame_fn
from ..data.video_io import read_video_frames
from ..data.windowing import compute_window_bounds
from ..signal_utils import (clip_resp_rate_from_peaks, detect_breath_peaks, estimate_resp_rate_bpm,
                            window_resp_rate_from_peaks)
from .common import required_modalities, save_report
from .step3_annotations import resp_on_grid


def load_modality_frames(paths, modality, grid, mask, cfg, out_hw):
    """Frames (N, H, W, C) uint8 : masque + redimensionnement ; IR -> 1 canal, RGB -> 3, rgb_ir -> 4."""
    mcfg = cfg["dataset"]["mask"]
    off = cfg["dataset"]["alignment"]["video_offset_sec"]
    fn = make_frame_fn(mask, mcfg["mode"], out_hw, mcfg["crop_margin_px"])
    parts = []
    for m in required_modalities(modality):
        fr, _, _ = read_video_frames(paths[m], target_times=grid, gray=(m == "ir"), frame_fn=fn, offset_sec=off)
        parts.append(fr)
    return np.concatenate(parts, axis=-1)


def run_preprocessing(cfg: dict, contract: dict, reports: dict) -> dict:
    spec = spec_from_contract(contract)
    pcfg = cfg["preprocessing"]
    al = cfg["dataset"]["alignment"]
    pdir = processed_dir(cfg)
    cache_root = pdir / "cache"
    rows, recs = [], []
    for a in reports["annotations"]["records"]:
        al_npz = np.load(a["aligned_path"])
        grid = al_npz["frame_timestamps"]
        mask = load_mask(a["paths"]["mask"], cfg["dataset"]["mask"]["format"])
        frames = load_modality_frames(a["paths"], spec.modality, grid, mask, cfg, spec.resolution)
        resp_al = al_npz["resp_aligned"]
        if not (frames.shape[0] == len(resp_al) == len(grid)):
            raise ValueError(f"{a['recording_id']}: video/cible desalignees "
                             f"({frames.shape[0]}, {len(resp_al)}, {len(grid)})")
        cdir = cache_root / a["recording_id"]
        cdir.mkdir(parents=True, exist_ok=True)
        np.save(cdir / "frames.npy", frames)
        np.savez(cdir / "meta.npz", frame_timestamps=grid, resp_aligned=resp_al)
        cl = np.load(a["cleaned_path"])
        fs, t0 = float(cl["fs_hz"]), float(cl["t0"])
        method = pcfg.get("resp_ref_method", "peaks_ibi")
        bpm_rng = tuple(pcfg["resp_bpm_range"])
        ctx, maxp = float(pcfg.get("resp_ref_context_sec", 12.0)), float(pcfg.get("max_pause_sec", 6.0))
        peak_t = (t0 + detect_breath_peaks(cl["signal"], fs) + al["resp_offset_sec"] - al["video_offset_sec"])
        clip_rate = clip_resp_rate_from_peaks(peak_t, maxp, bpm_rng)
        bounds = compute_window_bounds(len(grid), spec.window_frames, spec.stride_frames)
        wins = []
        for (s, e) in bounds:
            ts, te = s / spec.target_fps, e / spec.target_fps
            n = int(round((te - ts) * fs))
            tgrid = ts + np.arange(n) / fs
            native = resp_on_grid(cl["signal"], fs, t0, tgrid, al["resp_offset_sec"], al["video_offset_sec"])
            wins.append((s, e, ts, te, native))
        stds = np.array([np.std(w[4]) for w in wins]) if wins else np.array([])
        ref = float(np.median(stds)) if stds.size else 0.0
        thr = pcfg["activity_rel_threshold"] * ref
        lab, dyn = al_npz["motion_label_frame"], al_npz["motion_dynamics_frame"]
        for (s, e, ts, te, native), sd in zip(wins, stds):
            if method == "peaks_ibi":
                wr = window_resp_rate_from_peaks(peak_t, ts, te, ctx, maxp, bpm_rng)
                active = float(sd >= thr and sd > 1e-6 and wr["active_fraction"] >= 0.5)
                rr = wr["rate_bpm"] if active else float("nan")
                local = wr["local_rate_bpm"]
            else:  # "fft" : FFT sur la fenetre (resolution grossiere, deconseille sur 4 s)
                active = float(sd >= thr and sd > 1e-6)
                rr = estimate_resp_rate_bpm(native, fs, bpm_rng) if active else float("nan")
                local = rr
            valid = float(np.isfinite(rr))
            rows.append({
                "window_id": f"{a['recording_id']}_{s:05d}", "recording_id": a["recording_id"],
                "subject_id": a["subject_id"], "start_frame": s, "end_frame": e, "start_sec": ts, "end_sec": te,
                "total_frames": len(grid), "cache_dir": str(cdir.relative_to(pdir)).replace("\\", "/"),
                "resp_rate_bpm": rr if valid else 0.0, "resp_rate_valid": valid,
                "resp_rate_bpm_local": local, "resp_rate_bpm_clip": clip_rate, "resp_ref_method": method, "resp_activity": active,
                "motion_label": int(lab[s:e].mean() >= 0.5),
                "dyn_amplitude": float(dyn[s:e, 0].mean()), "dyn_velocity": float(dyn[s:e, 1].mean()),
                "dyn_traj": float(dyn[s:e, 2].max()),
            })
        recs.append({"recording_id": a["recording_id"], "subject_id": a["subject_id"], "n_frames": int(len(grid)),
                     "n_windows": len(wins), "mask_status": a["mask_status"],
                     "mask_mode_used": cfg["dataset"]["mask"]["mode"] if a["mask_status"] == "ok" else "full_frame_fallback"})
    df = pd.DataFrame(rows)
    df.to_csv(pdir / "windows_manifest.csv", index=False)
    report = {
        "step": "preprocessing", "n_recordings": len(recs), "n_windows": int(len(df)),
        "window_frames": spec.window_frames, "stride_frames": spec.stride_frames,
        "modality": spec.modality, "resolution": list(spec.resolution), "channels": spec.channels,
        "positive_window_fraction": float(df["motion_label"].mean()) if len(df) else None,
        "active_resp_window_fraction": float(df["resp_activity"].mean()) if len(df) else None,
        "manifest": "windows_manifest.csv", "records": recs,
    }
    save_report(cfg, "preprocessing", report)
    return report
