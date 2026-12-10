"""Diagnostic de la baseline non apprise (synchronisation, fs_hz, durees, ROI thoracique).

100 % local. Les figures de controle basse resolution (incluant des frames) sont ecrites
strictement dans data/air_raw/_diagnostic_controls/ (exclu de Git par .gitignore).
"""
import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd
from PIL import Image

from nannycare.config import load_config, load_contract, processed_dir, resolve_path, save_json
from nannycare.contract import spec_from_contract
from nannycare.data.index import discover_recordings
from nannycare.data.video_io import probe_video_metadata
from nannycare.models.baseline_motion_resp import extract_thoracic_motion_signal
from nannycare.signal_utils import bandpass


def xcorr_lags(a: np.ndarray, b: np.ndarray, fs: float, max_lag_sec: float = 3.0):
    """Correlation croisee normalisee entre a (reference) et b (mouvement video) sur [-max_lag, +max_lag].

    lag > 0 signifie que b (video) est en retard par rapport a a (HDF5).
    """
    a = (a - a.mean()) / (a.std() + 1e-8)
    b = (b - b.mean()) / (b.std() + 1e-8)
    max_k = int(round(max_lag_sec * fs))
    lags, vals = [], []
    for k in range(-max_k, max_k + 1):
        if k >= 0:
            x, y = a[:len(a) - k], b[k:]
        else:
            x, y = a[-k:], b[:len(b) + k]
        c = float(np.dot(x, y) / max(len(x), 1))
        lags.append(k / fs)
        vals.append(c)
    lags, vals = np.asarray(lags), np.asarray(vals)
    i0 = int(np.argmin(np.abs(lags)))
    i_pos = int(np.argmax(vals))
    i_abs = int(np.argmax(np.abs(vals)))
    return {
        "lags": lags, "vals": vals,
        "corr_lag0": float(vals[i0]),
        "best_pos_lag_sec": float(lags[i_pos]), "best_pos_corr": float(vals[i_pos]),
        "best_abs_lag_sec": float(lags[i_abs]), "best_abs_corr": float(vals[i_abs]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/air400_real.yaml")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    cfg = load_config(args.config)
    contract = load_contract(cfg)
    spec = spec_from_contract(contract)
    pdir = processed_dir(cfg)
    out_dir = resolve_path(cfg, cfg["paths"]["raw_dir"]) / "_diagnostic_controls"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Mesure exhaustive fs_hz et duree HDF5 vs MP4 sur TOUS les 374 fichiers
    recs = discover_recordings(cfg)
    audit_rows = []
    for r in recs:
        if not (r["ir"] and r["hdf5"]):
            continue
        vm = probe_video_metadata(r["ir"])
        with h5py.File(r["hdf5"], "r") as f:
            n_h5 = int(f["respiration"].shape[0])
        fs_declared = float(r["hdf5_fs_hz"]) if r.get("hdf5_fs_hz") is not None else float(n_h5 / vm["duration_sec"])
        dur_h5 = n_h5 / fs_declared
        fs_implied = n_h5 / vm["duration_sec"]
        audit_rows.append({
            "recording_id": r["recording_id"],
            "archive": "AIR_125" if r["recording_id"].startswith("AIR125_") else "AIR_400",
            "subject_id": r["subject_id"],
            "n_h5": n_h5,
            "n_mp4_frames": vm["num_frames"],
            "mp4_fps": round(vm["fps"], 4),
            "mp4_dur_sec": round(vm["duration_sec"], 3),
            "fs_declared_hz": round(fs_declared, 4),
            "fs_implied_from_mp4_hz": round(fs_implied, 4),
            "h5_dur_sec": round(dur_h5, 3),
            "dur_diff_sec": round(abs(dur_h5 - vm["duration_sec"]), 3),
            "dur_gt_1s": abs(dur_h5 - vm["duration_sec"]) > 1.0,
        })
    adf = pd.DataFrame(audit_rows)

    # 2. Tirage reproductible de 10 videos (seed fixe : 5 AIR_125 + 5 AIR_400)
    rng = np.random.default_rng(args.seed)
    a125 = adf[adf["archive"] == "AIR_125"].sort_values("recording_id")
    a400 = adf[adf["archive"] == "AIR_400"].sort_values("recording_id")
    pick_125 = a125.iloc[sorted(rng.choice(len(a125), 5, replace=False))]
    pick_400 = a400.iloc[sorted(rng.choice(len(a400), 5, replace=False))]
    sample_df = pd.concat([pick_125, pick_400], ignore_index=True)

    # 3. Cross-correlation +/-3 s + superposition signaux + vignettes ROI 50 %
    sample_results = []
    fig_sync, axes = plt.subplots(10, 1, figsize=(10, 16), dpi=80)
    fig_roi, roi_axes = plt.subplots(2, 5, figsize=(10, 4.5), dpi=80)
    roi_axes = roi_axes.ravel()

    for idx, row in sample_df.iterrows():
        rid = row["recording_id"]
        cdir = pdir / "cache" / rid
        frames = np.load(cdir / "frames.npy", mmap_mode="r")
        meta = np.load(cdir / "meta.npz")
        ts = meta["frame_timestamps"]
        resp_ref = meta["resp_aligned"].astype(np.float64)

        mot = extract_thoracic_motion_signal(frames)
        mot_bp = bandpass(mot, spec.target_fps, (spec.rate_range[0] / 60.0, min(spec.rate_range[1] / 60.0, 0.45 * spec.target_fps)))
        xc = xcorr_lags(resp_ref, mot_bp, spec.target_fps, max_lag_sec=3.0)

        # Also check unsigned motion energy (|frame[t]-frame[t-1]|) in central 50% ROI
        x_roi = frames[:, 56:168, 56:168, 0].astype(np.float64)
        abs_diff = np.zeros(len(frames))
        abs_diff[1:] = np.abs(np.diff(x_roi, axis=0)).mean(axis=(1, 2))
        abs_bp = bandpass(abs_diff, spec.target_fps, (spec.rate_range[0] / 60.0, min(spec.rate_range[1] / 60.0, 0.45 * spec.target_fps)))
        xc_abs = xcorr_lags(resp_ref, abs_bp, spec.target_fps, max_lag_sec=3.0)

        sample_results.append({
            **row.to_dict(),
            "corr_lag0": round(xc["corr_lag0"], 3),
            "best_abs_lag_sec": round(xc["best_abs_lag_sec"], 2),
            "best_abs_corr": round(xc["best_abs_corr"], 3),
            "best_pos_lag_sec": round(xc["best_pos_lag_sec"], 2),
            "best_pos_corr": round(xc["best_pos_corr"], 3),
            "absdiff_best_lag_sec": round(xc_abs["best_abs_lag_sec"], 2),
            "absdiff_best_corr": round(xc_abs["best_abs_corr"], 3),
        })

        # Plot 1: 25 s zoom [5, 30]
        ax = axes[idx]
        m = (ts >= 5.0) & (ts <= 30.0)
        r_n = (resp_ref[m] - resp_ref[m].mean()) / (resp_ref[m].std() + 1e-8)
        v_n = (mot_bp[m] - mot_bp[m].mean()) / (mot_bp[m].std() + 1e-8)
        ax.plot(ts[m], r_n, label="HDF5 respiration (4 Hz)", lw=1.2)
        ax.plot(ts[m], v_n, label="Video diff ROI 50 % (4 Hz)", lw=1.0, alpha=0.85)
        ax.set_title(f"{rid} | lag0={xc['corr_lag0']:.2f} | opt_lag={xc['best_abs_lag_sec']:+.2f}s (r={xc['best_abs_corr']:+.2f}) | absdiff_r={xc_abs['best_abs_corr']:+.2f}", fontsize=8)
        ax.set_ylabel("z", fontsize=7)
        if idx == 0:
            ax.legend(loc="upper right", fontsize=7)
        if idx == 9:
            ax.set_xlabel("Temps (s)", fontsize=8)

        # Plot 2: low-res 112x112 frame with 50% central ROI rectangle
        fr0 = np.asarray(Image.fromarray(frames[len(frames) // 2, :, :, 0]).resize((112, 112)))
        rax = roi_axes[idx]
        rax.imshow(fr0, cmap="gray", vmin=0, vmax=255)
        rect = patches.Rectangle((28, 28), 56, 56, linewidth=1.5, edgecolor="red", facecolor="none")
        rax.add_patch(rect)
        rax.set_title(rid, fontsize=8)
        rax.axis("off")

    fig_sync.tight_layout()
    sync_path = out_dir / "sync_10videos_lowres.png"
    fig_sync.savefig(sync_path)
    plt.close(fig_sync)

    fig_roi.tight_layout()
    roi_path = out_dir / "roi_overlay_10videos_lowres.png"
    fig_roi.savefig(roi_path)
    plt.close(fig_roi)

    # Summary stats over all 374 files
    summary = {
        "n_files_audited": int(len(adf)),
        "fs_declared_counts": {
            "AIR_125": adf[adf["archive"] == "AIR_125"]["fs_declared_hz"].round(2).value_counts().to_dict(),
            "AIR_400": adf[adf["archive"] == "AIR_400"]["fs_declared_hz"].round(2).value_counts().to_dict(),
        },
        "fs_implied_from_mp4_range": {
            "AIR_125": [float(adf[adf["archive"] == "AIR_125"]["fs_implied_from_mp4_hz"].min()),
                        float(adf[adf["archive"] == "AIR_125"]["fs_implied_from_mp4_hz"].max())],
            "AIR_400": [float(adf[adf["archive"] == "AIR_400"]["fs_implied_from_mp4_hz"].min()),
                        float(adf[adf["archive"] == "AIR_400"]["fs_implied_from_mp4_hz"].max())],
        },
        "n_dur_diff_gt_1s": int(adf["dur_gt_1s"].sum()),
        "max_dur_diff_sec": float(adf["dur_diff_sec"].max()),
        "dur_diff_gt_1s_files": adf[adf["dur_gt_1s"]][["recording_id", "h5_dur_sec", "mp4_dur_sec", "dur_diff_sec"]].to_dict("records"),
        "sample_10": sample_results,
        "sync_figure": str(sync_path),
        "roi_figure": str(roi_path),
    }
    save_json(summary, out_dir / "diagnostic_summary.json")
    print("Audited files:", summary["n_files_audited"])
    print("fs_declared_counts:", summary["fs_declared_counts"])
    print("n_dur_diff_gt_1s:", summary["n_dur_diff_gt_1s"], "max_dur_diff_sec:", summary["max_dur_diff_sec"])
    if summary["dur_diff_gt_1s_files"]:
        print("Files > 1s diff (first 10):", summary["dur_diff_gt_1s_files"][:10])
    print("\n=== 10 SAMPLED VIDEOS ===")
    for r in sample_results:
        print(f"  {r['recording_id']:14s} | lag0={r['corr_lag0']:+.3f} | opt_lag={r['best_abs_lag_sec']:+.2f}s (r={r['best_abs_corr']:+.3f}) | absdiff_lag={r['absdiff_best_lag_sec']:+.2f}s (r={r['absdiff_best_corr']:+.3f}) | fs={r['fs_declared_hz']:.2f} | h5={r['h5_dur_sec']:.2f}s mp4={r['mp4_dur_sec']:.2f}s (diff={r['dur_diff_sec']:.2f}s)")


if __name__ == "__main__":
    main()
