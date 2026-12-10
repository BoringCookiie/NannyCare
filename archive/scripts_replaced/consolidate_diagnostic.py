"""Consolidation statistique du diagnostic sur les 374 paires (aucun entrainement).

1. Distribution complete des correlations (+/-3 s) sur les 374 paires (par archive et groupe),
   pour 3 tailles de ROI (50 %, 80 %, full_frame) et 2 signaux (derive diff vs brut non derive).
2. Detection des decalages au bord (+/-3 s) + correlation glissante (fenetres 24 s, pas 6 s).
3. Test explicite des hypotheses (a) effet derivee vs (b) latence de synchro par groupe.
4. Comparaison LOGO des 3 tailles de ROI (moyenne +/- std ET mediane par fold).
5. Grille de controle basse resolution floutee (10 videos x 3 ROI) dans data/air_raw/_diagnostic_controls/.
6. Verification du reechantillonnage 15 Hz -> 4 Hz sur les 25 fichiers 15 Hz (dont AIR125_S01_009).
"""
import argparse

import _bootstrap  # noqa: F401
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd
from PIL import Image, ImageFilter

from nannycare.config import artifacts_dir, load_config, load_contract, processed_dir, resolve_path, save_json
from nannycare.contract import spec_from_contract
from nannycare.data.index import discover_recordings
from nannycare.evaluation.logo import make_logo_folds, summarize_logo_metrics
from nannycare.evaluation.metrics import rate_error_metrics
from nannycare.models.baseline_motion_resp import extract_thoracic_motion_signal
from nannycare.signal_utils import bandpass, detect_breath_peaks, window_resp_rate_from_peaks


def xcorr_lags(a: np.ndarray, b: np.ndarray, fs: float, max_lag_sec: float = 3.0):
    a = (a - a.mean()) / (a.std() + 1e-8)
    b = (b - b.mean()) / (b.std() + 1e-8)
    max_k = int(round(max_lag_sec * fs))
    lags, vals = [], []
    for k in range(-max_k, max_k + 1):
        if k >= 0:
            x, y = a[:len(a) - k], b[k:]
        else:
            x, y = a[-k:], b[:len(b) + k]
        vals.append(float(np.dot(x, y) / max(len(x), 1)))
        lags.append(k / fs)
    lags, vals = np.asarray(lags), np.asarray(vals)
    i_abs = int(np.argmax(np.abs(vals)))
    i0 = int(np.argmin(np.abs(lags)))
    return float(lags[i_abs]), float(vals[i_abs]), float(vals[i0])


def sliding_xcorr_stability(a: np.ndarray, b: np.ndarray, fs: float, win_sec: float = 24.0,
                            step_sec: float = 6.0, max_lag_sec: float = 3.0):
    w = int(round(win_sec * fs))
    st = int(round(step_sec * fs))
    lags, corrs = [], []
    for s in range(0, len(a) - w + 1, st):
        lg, cr, _ = xcorr_lags(a[s:s + w], b[s:s + w], fs, max_lag_sec=max_lag_sec)
        lags.append(lg)
        corrs.append(abs(cr))
    if not lags:
        return {"n_win": 0, "lag_std": float("nan"), "lag_median": float("nan"), "abs_corr_median": float("nan")}
    return {
        "n_win": len(lags),
        "lag_std": float(np.std(lags, ddof=1) if len(lags) > 1 else 0.0),
        "lag_median": float(np.median(lags)),
        "abs_corr_median": float(np.median(corrs)),
    }


def extract_raw_mean_signal(frames: np.ndarray, roi_frac: float) -> np.ndarray:
    x = frames[..., 0].astype(np.float64) if frames.ndim == 4 else frames.astype(np.float64)
    _, h, w = x.shape
    if roi_frac >= 0.999:
        return x.mean(axis=(1, 2))
    r0, r1 = int(h * (0.5 - roi_frac / 2)), int(h * (0.5 + roi_frac / 2))
    c0, c1 = int(w * (0.5 - roi_frac / 2)), int(w * (0.5 + roi_frac / 2))
    return x[:, r0:r1, c0:c1].mean(axis=(1, 2))


def dist_stats(series_abs: pd.Series) -> dict:
    a = series_abs.dropna().to_numpy()
    return {
        "n": int(len(a)),
        "q25": round(float(np.percentile(a, 25)), 3),
        "median": round(float(np.median(a)), 3),
        "q75": round(float(np.percentile(a, 75)), 3),
        "pct_gt_03": round(float((a > 0.3).mean() * 100), 1),
        "pct_gt_05": round(float((a > 0.5).mean() * 100), 1),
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

    df = pd.read_csv(pdir / "windows_manifest.csv")
    recs = discover_recordings(cfg)
    rec_by_id = {r["recording_id"]: r for r in recs}

    band = (spec.rate_range[0] / 60.0, min(spec.rate_range[1] / 60.0, 0.45 * spec.target_fps))
    roi_specs = {"roi50": 0.5, "roi80": 0.8, "full_frame": 1.0}

    # Pre-allocate LOGO predictions for peaks baseline across 3 ROI sizes
    preds_roi = {k: np.full(len(df), np.nan, dtype=np.float64) for k in roi_specs}
    pop_rows = []
    resamp_15hz_rows = []

    for cdir, g in df.groupby("cache_dir"):
        rid = g["recording_id"].iloc[0]
        sid = g["subject_id"].iloc[0]
        archive = "AIR_125" if rid.startswith("AIR125_") else "AIR_400"
        frames = np.load(pdir / cdir / "frames.npy", mmap_mode="r")
        meta = np.load(pdir / cdir / "meta.npz")
        ts = meta["frame_timestamps"]
        resp_ref = meta["resp_aligned"].astype(np.float64)

        row = {"recording_id": rid, "archive": archive, "subject_id": sid, "n_frames_4hz": int(len(ts))}

        # 6. Check 15 Hz resampling
        rinfo = rec_by_id.get(rid)
        if rinfo and rinfo.get("hdf5"):
            with h5py.File(rinfo["hdf5"], "r") as f:
                n_h5 = int(f["respiration"].shape[0])
            if archive == "AIR_125" and n_h5 == 900:
                resamp_15hz_rows.append({
                    "recording_id": rid,
                    "n_samples_h5_before": n_h5,
                    "n_samples_4hz_after": int(len(resp_ref)),
                    "t_first_sec": float(ts[0]),
                    "t_last_sec": float(ts[-1]),
                    "truncated": bool(ts[-1] < 50.0),
                })

        idx = g.index.to_numpy()
        starts, ends = g["start_frame"].to_numpy(), g["end_frame"].to_numpy()

        for rname, rfrac in roi_specs.items():
            # Derived signal (current baseline)
            s_diff = extract_thoracic_motion_signal(frames, roi_frac=rfrac)
            s_diff_bp = bandpass(s_diff, spec.target_fps, band)
            lag_d, corr_d, corr0_d = xcorr_lags(resp_ref, s_diff_bp, spec.target_fps, 3.0)
            row[f"{rname}_diff_lag"] = lag_d
            row[f"{rname}_diff_corr"] = corr_d
            row[f"{rname}_diff_abs_corr"] = abs(corr_d)
            row[f"{rname}_diff_lag0"] = corr0_d
            row[f"{rname}_diff_at_bound"] = bool(abs(lag_d) >= 3.0 - 1e-6)

            # Non-derived signal (raw spatial mean, bandpassed)
            s_raw = extract_raw_mean_signal(frames, roi_frac=rfrac)
            s_raw_bp = bandpass(s_raw, spec.target_fps, band)
            lag_r, corr_r, corr0_r = xcorr_lags(resp_ref, s_raw_bp, spec.target_fps, 3.0)
            row[f"{rname}_raw_lag"] = lag_r
            row[f"{rname}_raw_corr"] = corr_r
            row[f"{rname}_raw_abs_corr"] = abs(corr_r)

            if rname == "roi50":
                sl = sliding_xcorr_stability(resp_ref, s_diff_bp, spec.target_fps, 24.0, 6.0, 3.0)
                row["roi50_sliding_lag_std"] = sl["lag_std"]
                row["roi50_sliding_abs_corr_med"] = sl["abs_corr_median"]

            # LOGO peaks prediction for this ROI size
            pt = detect_breath_peaks(s_diff_bp, spec.target_fps, min_distance_sec=0.6, min_rel_height=0.20)
            for j, (s, e) in enumerate(zip(starts, ends)):
                preds_roi[rname][idx[j]] = window_resp_rate_from_peaks(
                    pt, s / spec.target_fps, e / spec.target_fps,
                    context_sec=12.0, max_pause_sec=6.0, bpm_range=spec.rate_range)["rate_bpm"]

        pop_rows.append(row)

    pdf = pd.DataFrame(pop_rows)

    # 1. Population distributions
    pop_summary = {}
    for rname in roi_specs:
        col = f"{rname}_diff_abs_corr"
        pop_summary[rname] = {
            "all_374": dist_stats(pdf[col]),
            "by_archive": {arch: dist_stats(g[col]) for arch, g in pdf.groupby("archive")},
            "by_session_group": {grp: dist_stats(g[col]) for grp, g in pdf.groupby("subject_id")},
            "raw_all_374": dist_stats(pdf[f"{rname}_raw_abs_corr"]),
        }

    # 2. Boundary lags (+/-3 s) and sliding stability (roi50)
    bound_df = pdf[pdf["roi50_diff_at_bound"]].sort_values("recording_id")
    boundary_info = {
        "count_roi50": int(len(bound_df)),
        "pct_roi50": round(float(len(bound_df) / len(pdf) * 100), 1),
        "count_roi80": int(pdf["roi80_diff_at_bound"].sum()),
        "count_full_frame": int(pdf["full_frame_diff_at_bound"].sum()),
        "recordings_roi50": bound_df["recording_id"].tolist(),
        "sliding_lag_std_all": {
            "q25": round(float(pdf["roi50_sliding_lag_std"].quantile(0.25)), 2),
            "median": round(float(pdf["roi50_sliding_lag_std"].median()), 2),
            "q75": round(float(pdf["roi50_sliding_lag_std"].quantile(0.75)), 2),
        },
        "sliding_lag_std_high_corr_gt05": {
            "n": int((pdf["roi50_diff_abs_corr"] > 0.5).sum()),
            "median": round(float(pdf.loc[pdf["roi50_diff_abs_corr"] > 0.5, "roi50_sliding_lag_std"].median()), 2)
            if (pdf["roi50_diff_abs_corr"] > 0.5).any() else None,
        },
    }

    # 3. Hypothesis test (a) derivative effect vs (b) real sync latency on reliable high-corr subset
    hi = pdf[(pdf["roi50_diff_abs_corr"] > 0.5) & (~pdf["roi50_diff_at_bound"])].copy()
    hi["delta_lag_diff_minus_raw"] = hi["roi50_diff_lag"] - hi["roi50_raw_lag"]
    lag_hyp = {
        "n_reliable_high_corr": int(len(hi)),
        "diff_lag_median": round(float(hi["roi50_diff_lag"].median()), 3) if len(hi) else None,
        "diff_lag_iqr": [round(float(hi["roi50_diff_lag"].quantile(0.25)), 3),
                         round(float(hi["roi50_diff_lag"].quantile(0.75)), 3)] if len(hi) else None,
        "raw_lag_median": round(float(hi["roi50_raw_lag"].median()), 3) if len(hi) else None,
        "raw_lag_iqr": [round(float(hi["roi50_raw_lag"].quantile(0.25)), 3),
                        round(float(hi["roi50_raw_lag"].quantile(0.75)), 3)] if len(hi) else None,
        "delta_diff_minus_raw_median": round(float(hi["delta_lag_diff_minus_raw"].median()), 3) if len(hi) else None,
        "delta_diff_minus_raw_iqr": [round(float(hi["delta_lag_diff_minus_raw"].quantile(0.25)), 3),
                                     round(float(hi["delta_lag_diff_minus_raw"].quantile(0.75)), 3)] if len(hi) else None,
        "raw_lag_by_group": {
            grp: {
                "n": int(len(g)),
                "raw_lag_median": round(float(g["roi50_raw_lag"].median()), 3),
                "raw_lag_std": round(float(g["roi50_raw_lag"].std(ddof=1) if len(g) > 1 else 0.0), 3),
                "diff_lag_median": round(float(g["roi50_diff_lag"].median()), 3),
                "diff_lag_std": round(float(g["roi50_diff_lag"].std(ddof=1) if len(g) > 1 else 0.0), 3),
            }
            for grp, g in hi.groupby("subject_id")
        },
    }

    # 4. LOGO comparison across 3 ROI sizes (mean +/- std AND median across folds)
    ambiguous = set(df["subject_id"].unique())
    folds = make_logo_folds(df, ambiguous_groups=ambiguous, include_ambiguous=True)
    logo_roi = {}
    for rname in roi_specs:
        pred_all = preds_roi[rname]
        frows = []
        for f in folds:
            m = (df["subject_id"] == f["test_group"]).to_numpy()
            ref = df.loc[m, "resp_rate_bpm"].to_numpy()
            valid = (df.loc[m, "resp_rate_valid"].to_numpy() > 0.5) & np.isfinite(pred_all[m])
            met = rate_error_metrics(pred_all[m], ref, valid)
            frows.append({"fold": f["fold"], "test_group": f["test_group"], "n_windows": int(m.sum()), **met})
        summ = summarize_logo_metrics(frows)
        meds = {}
        for k in ("mae_bpm", "rmse_bpm", "pearson"):
            vals = [r[k] for r in frows if r.get(k) is not None and np.isfinite(r[k])]
            meds[k] = round(float(np.median(vals)), 3) if vals else None
        logo_roi[rname] = {"folds": frows, "mean_std": summ, "median": meds}

    # 5. Anonymized / blurred low-res control grid (10 videos x 3 ROIs) for team validation
    rng = np.random.default_rng(args.seed)
    a125 = pdf[pdf["archive"] == "AIR_125"].sort_values("recording_id")
    a400 = pdf[pdf["archive"] == "AIR_400"].sort_values("recording_id")
    sample10 = pd.concat([a125.iloc[sorted(rng.choice(len(a125), 5, replace=False))],
                          a400.iloc[sorted(rng.choice(len(a400), 5, replace=False))]], ignore_index=True)

    fig, axes = plt.subplots(2, 5, figsize=(11, 4.8), dpi=80)
    axes = axes.ravel()
    for i, srow in sample10.iterrows():
        rid = srow["recording_id"]
        fr = np.load(pdir / "cache" / rid / "frames.npy", mmap_mode="r")
        mid_img = Image.fromarray(fr[len(fr) // 2, :, :, 0]).resize((80, 80)).filter(ImageFilter.GaussianBlur(radius=1.5))
        ax = axes[i]
        ax.imshow(np.asarray(mid_img), cmap="gray", vmin=0, vmax=255)
        # 50 % (red), 80 % (yellow), 100 % full_frame (cyan)
        ax.add_patch(patches.Rectangle((0.5, 0.5), 78.5, 78.5, lw=1.2, ec="cyan", fc="none", ls="--"))
        ax.add_patch(patches.Rectangle((8, 8), 64, 64, lw=1.3, ec="yellow", fc="none"))
        ax.add_patch(patches.Rectangle((20, 20), 40, 40, lw=1.5, ec="red", fc="none"))
        ax.set_title(rid, fontsize=8)
        ax.axis("off")
    fig.suptitle("Grille de controle 3 ROI (basse res. floutee, validation equipe requise) : rouge=50 %, jaune=80 %, cyan=100 %", fontsize=9)
    fig.tight_layout()
    grid_path = out_dir / "roi_3sizes_grid_10videos_lowres.png"
    fig.savefig(grid_path)
    plt.close(fig)

    out = {
        "n_pairs": int(len(pdf)),
        "population_correlations": pop_summary,
        "boundary_lags_and_stability": boundary_info,
        "lag_hypotheses_test": lag_hyp,
        "logo_roi_comparison_peaks": logo_roi,
        "resampling_15hz_check": {
            "n_15hz_files": len(resamp_15hz_rows),
            "n_truncated": int(sum(r["truncated"] for r in resamp_15hz_rows)),
            "example_AIR125_S01_009": next((r for r in resamp_15hz_rows if r["recording_id"] == "AIR125_S01_009"), None),
        },
        "control_grid_path": str(grid_path),
    }
    save_json(out, artifacts_dir(cfg) / "metrics" / "diagnostic_consolidated_374.json")

    print("=== 1. POPULATION CORRELATIONS (374 PAIRS) ===")
    for rname, d in pop_summary.items():
        print(f"  {rname} (diff): all={d['all_374']} | raw_all={d['raw_all_374']}")
        print(f"    by_archive: {d['by_archive']}")
        print(f"    by_group:   {d['by_session_group']}")
    print("\n=== 2. BOUNDARY LAGS (+/-3s) & SLIDING STABILITY ===")
    print(" ", {k: v for k, v in boundary_info.items() if k != "recordings_roi50"})
    print("  recordings_roi50 count:", len(boundary_info["recordings_roi50"]))
    print("\n=== 3. LAG HYPOTHESES (a: diff vs raw, b: by group) ===")
    print(" ", lag_hyp)
    print("\n=== 4. LOGO ROI COMPARISON (peaks baseline) ===")
    for rname, d in logo_roi.items():
        ms = d["mean_std"]
        print(f"  {rname:10s} | MAE={ms['mae_bpm']['mean']:.2f}+/-{ms['mae_bpm']['std']:.2f} (med={d['median']['mae_bpm']:.2f}) | RMSE={ms['rmse_bpm']['mean']:.2f}+/-{ms['rmse_bpm']['std']:.2f} (med={d['median']['rmse_bpm']:.2f}) | r={ms['pearson']['mean']:.3f}+/-{ms['pearson']['std']:.3f} (med={d['median']['pearson']:.3f})")
    print("\n=== 6. 15 Hz RESAMPLING CHECK ===")
    print(" ", out["resampling_15hz_check"])


if __name__ == "__main__":
    main()
