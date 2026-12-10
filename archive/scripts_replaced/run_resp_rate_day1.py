"""Jour 1 - Estimation frequence respiratoire uniquement (protocole LOGO, 6 groupes de session).

1. Precalcule et cache le flux optique dense Farneback (112x112, 4 Hz) en .npy hors Git
   (data/processed_air/optical_flow_112/).
2. Construit les fenetres de 20 s et 30 s (pas 5 s, 4 Hz) avec reference HDF5 calculee sur la
   MEME fenetre, ainsi que l'option mediane glissante 30 s sur fenetres courtes (4 s, pas 1 s).
3. Evalue en LOGO :
   - Baseline constante (mediane de frequence du train predite sur le test) ;
   - Estimateur spectral non appris sur le flux optique ROI projete sur PC1 (PCA), bande [0,25 ; 0,75] Hz ;
   - Distribution nulle (decalages circulaires / permutation de la reference) pour le Pearson.
4. Determine si le critere de passage au Jour 2 (MAE < baseline constante sur >= 4/6 folds) est atteint.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import _bootstrap  # noqa: F401
import cv2
import numpy as np
import pandas as pd

from nannycare.config import artifacts_dir, load_config, load_contract, processed_dir, save_json
from nannycare.contract import spec_from_contract
from nannycare.data.windowing import compute_window_bounds
from nannycare.evaluation.logo import make_logo_folds, summarize_logo_metrics
from nannycare.evaluation.metrics import rate_error_metrics
from nannycare.signal_utils import bandpass, detect_breath_peaks, estimate_resp_rate_bpm, window_resp_rate_from_peaks


def compute_and_cache_flow(rec_item):
    """Calcule le flux optique Farneback (112x112, 4 Hz) et le sauve en float16 .npy."""
    rid, frames_path, flow_path = rec_item
    if flow_path.exists():
        return rid, False
    frames = np.load(frames_path, mmap_mode="r")
    n = frames.shape[0]
    small = np.empty((n, 112, 112), dtype=np.uint8)
    for t in range(n):
        small[t] = cv2.resize(frames[t, :, :, 0], (112, 112), interpolation=cv2.INTER_AREA)
    flow = np.zeros((n, 112, 112, 2), dtype=np.float16)
    for t in range(1, n):
        f = cv2.calcOpticalFlowFarneback(
            small[t - 1], small[t], None,
            pyr_scale=0.5, levels=3, winsize=15, iterations=3,
            poly_n=5, poly_sigma=1.2, flags=0,
        )
        flow[t] = f.astype(np.float16)
    flow_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(flow_path, flow)
    return rid, True


def pca_flow_1d(flow_win: np.ndarray, roi_frac: float = 0.5) -> np.ndarray:
    """flow_win : (W, H, W_img, 2). Flux moyen dans le ROI -> projection PC1 (SVD)."""
    _, h, w, _ = flow_win.shape
    r0, r1 = int(h * (0.5 - roi_frac / 2)), int(h * (0.5 + roi_frac / 2))
    c0, c1 = int(w * (0.5 - roi_frac / 2)), int(w * (0.5 + roi_frac / 2))
    # Vecteur de flux moyen (ux(t), uy(t)) dans la ROI centrale
    v = flow_win[:, r0:r1, c0:c1, :].astype(np.float64).mean(axis=(1, 2))  # (T, 2)
    vc = v - v.mean(axis=0, keepdims=True)
    if np.linalg.norm(vc) < 1e-12:
        return np.zeros(len(v), dtype=np.float64)
    _, _, vt = np.linalg.svd(vc, full_matrices=False)
    return vc @ vt[0]


def spectral_bpm_from_flow(flow_win: np.ndarray, fs: float = 4.0, band_hz=(0.25, 0.75), roi_frac: float = 0.5) -> float:
    sig = pca_flow_1d(flow_win, roi_frac=roi_frac)
    if len(sig) >= 15:
        sig = bandpass(sig, fs, band_hz)
    return estimate_resp_rate_bpm(sig, fs, bpm_range=(band_hz[0] * 60.0, band_hz[1] * 60.0), pad_factor=32)


def evaluate_logo_window_table(wdf: pd.DataFrame, folds: list[dict], rng: np.random.Generator) -> dict:
    """Evalue baseline constante vs estimateur spectral flux optique en LOGO + nulle Pearson."""
    const_folds, flow_folds, null_pearsons = [], [], []
    beats_count = 0
    for f in folds:
        tg = f["test_group"]
        tr = wdf[(wdf["subject_id"] != tg) & (wdf["ref_valid"])]
        te = wdf[(wdf["subject_id"] == tg) & (wdf["ref_valid"])]
        tr_med = float(tr["ref_bpm"].median())

        ref_te = te["ref_bpm"].to_numpy()
        pred_const = np.full_like(ref_te, tr_med)
        pred_flow = te["flow_bpm"].to_numpy()
        ok_flow = np.isfinite(pred_flow)

        m_const = rate_error_metrics(pred_const, ref_te, np.ones(len(ref_te)))
        m_flow = rate_error_metrics(pred_flow, ref_te, ok_flow)
        # Align const evaluation strictly on same valid-flow subset for fair comparison too
        m_const_same = rate_error_metrics(pred_const, ref_te, ok_flow)

        beat = bool(m_flow["mae_bpm"] is not None and m_flow["mae_bpm"] < m_const_same["mae_bpm"])
        if beat:
            beats_count += 1

        # Null Pearson (50 circular shifts / permutations of test ref within fold)
        if ok_flow.sum() > 5:
            p_v, r_v = pred_flow[ok_flow], ref_te[ok_flow]
            if np.std(p_v) > 1e-6 and np.std(r_v) > 1e-6:
                for _ in range(50):
                    r_sh = rng.permutation(r_v)
                    null_pearsons.append(float(np.corrcoef(p_v, r_sh)[0, 1]))

        const_folds.append({"fold": f["fold"], "test_group": tg, "train_median_bpm": round(tr_med, 2),
                            "n_windows": int(len(te)), **m_const_same})
        flow_folds.append({"fold": f["fold"], "test_group": tg, "n_windows": int(len(te)),
                           "beats_const_mae": beat, **m_flow})

    def add_medians(frows):
        meds = {}
        for k in ("mae_bpm", "rmse_bpm", "pearson", "within_3bpm", "within_5bpm"):
            vals = [r[k] for r in frows if r.get(k) is not None and np.isfinite(r[k])]
            meds[k] = round(float(np.median(vals)), 3) if vals else None
        return meds

    return {
        "beats_const_folds": beats_count,
        "total_folds": len(folds),
        "const_baseline": {"folds": const_folds, "mean_std": summarize_logo_metrics(const_folds), "median": add_medians(const_folds)},
        "flow_spectral": {"folds": flow_folds, "mean_std": summarize_logo_metrics(flow_folds), "median": add_medians(flow_folds)},
        "null_pearson": {
            "median": round(float(np.median(null_pearsons)), 3) if null_pearsons else None,
            "p95": round(float(np.percentile(null_pearsons, 95)), 3) if null_pearsons else None,
            "n_draws": len(null_pearsons),
        },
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
    flow_dir = pdir / "optical_flow_112"
    flow_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    # Load recording table from existing 4s manifest (preserves exact 374 pairs & 6 session groups)
    m4 = pd.read_csv(pdir / "windows_manifest.csv")
    recs = m4.groupby("recording_id", as_index=False)[["subject_id", "cache_dir"]].first()

    # Step 3: Precompute & cache Farneback optical flow (112x112, 4 Hz)
    jobs = [(r["recording_id"], pdir / r["cache_dir"] / "frames.npy", flow_dir / f"{r['recording_id']}.npy")
            for _, r in recs.iterrows()]
    print(f"[day1] Farneback optical flow 112x112 sur {len(jobs)} videos...")
    n_new = 0
    with ThreadPoolExecutor(max_workers=6) as ex:
        for _, created in ex.map(compute_and_cache_flow, jobs):
            if created:
                n_new += 1
    print(f"[day1] flux optique pret ({n_new} nouveaux, {len(jobs) - n_new} deja en cache)")

    # Build windows for 20 s (stride 5 s), 30 s (stride 5 s), and 4 s rolling-30 s median
    win_tables = {"20s": [], "30s": [], "4s_roll30s": []}
    al = cfg["dataset"]["alignment"]
    fs_vid = spec.target_fps  # 4.0 Hz
    band_hz = (0.25, 0.75)    # [15, 45] resp/min

    for _, r in recs.iterrows():
        rid, sid = r["recording_id"], r["subject_id"]
        flow = np.load(flow_dir / f"{rid}.npy", mmap_mode="r")
        n_frames = flow.shape[0]
        cl = np.load(pdir / "cleaned_hdf5" / f"{rid}.npz")
        fs_h5, t0_h5 = float(cl["fs_hz"]), float(cl["t0"])
        peak_t = t0_h5 + detect_breath_peaks(cl["signal"], fs_h5) + al["resp_offset_sec"] - al["video_offset_sec"]

        # 20 s and 30 s windows (stride 5 s = 20 frames at 4 Hz)
        for label, w_sec in (("20s", 20.0), ("30s", 30.0)):
            wf = int(round(w_sec * fs_vid))
            sf = int(round(5.0 * fs_vid))
            for s, e in compute_window_bounds(n_frames, wf, sf):
                ts, te = s / fs_vid, e / fs_vid
                # Reference strictly on the SAME window [ts, te) from HDF5
                wr = window_resp_rate_from_peaks(peak_t, ts, te, context_sec=w_sec, max_pause_sec=6.0, bpm_range=(10.0, 90.0))
                ref_bpm = wr["rate_bpm"]
                ref_valid = bool(np.isfinite(ref_bpm) and wr["active_fraction"] >= 0.5)
                pred_bpm = spectral_bpm_from_flow(flow[s:e], fs=fs_vid, band_hz=band_hz, roi_frac=0.5)
                win_tables[label].append({
                    "recording_id": rid, "subject_id": sid, "start_frame": s, "end_frame": e,
                    "start_sec": ts, "end_sec": te, "ref_bpm": ref_bpm, "ref_valid": ref_valid,
                    "flow_bpm": pred_bpm,
                })

        # Short 4 s windows (stride 1 s) -> rolling median over last 30 s (27 windows of 4 s cover 30 s)
        wf4, sf4 = int(round(4.0 * fs_vid)), int(round(1.0 * fs_vid))
        b4 = compute_window_bounds(n_frames, wf4, sf4)
        p4 = np.array([spectral_bpm_from_flow(flow[s:e], fs=fs_vid, band_hz=band_hz, roi_frac=0.5) for s, e in b4])
        for i, (s, e) in enumerate(b4):
            te = e / fs_vid
            if te < 30.0 - 1e-6:
                continue
            ts30 = te - 30.0
            # All 4 s windows ending in (te - 30 + 4, te] -> last 27 windows (span exactly 30 s)
            j0 = max(0, i - 26)
            seg_p = p4[j0:i + 1]
            seg_p = seg_p[np.isfinite(seg_p)]
            med_pred = float(np.median(seg_p)) if len(seg_p) else float("nan")
            wr = window_resp_rate_from_peaks(peak_t, ts30, te, context_sec=30.0, max_pause_sec=6.0, bpm_range=(10.0, 90.0))
            ref_bpm = wr["rate_bpm"]
            ref_valid = bool(np.isfinite(ref_bpm) and wr["active_fraction"] >= 0.5)
            win_tables["4s_roll30s"].append({
                "recording_id": rid, "subject_id": sid, "start_frame": int(round(ts30 * fs_vid)), "end_frame": e,
                "start_sec": ts30, "end_sec": te, "ref_bpm": ref_bpm, "ref_valid": ref_valid,
                "flow_bpm": med_pred,
            })

    # Save 20s and 30s manifests for potential Day 2 training
    for k in ("20s", "30s"):
        pd.DataFrame(win_tables[k]).to_csv(pdir / f"windows_flow_{k}.csv", index=False)

    folds = make_logo_folds(recs, ambiguous_groups=set(recs["subject_id"].unique()), include_ambiguous=True)
    results = {}
    for label, rows in win_tables.items():
        wdf = pd.DataFrame(rows)
        results[label] = evaluate_logo_window_table(wdf, folds, rng)

    out = {
        "dataset": cfg["dataset"]["name"],
        "protocol": "LOGO (6 groupes de session AMBIGU, frequence respiratoire uniquement)",
        "optical_flow": {"method": "Farneback", "resolution": [112, 112], "fps": fs_vid, "roi_frac": 0.5,
                         "projection": "PCA PC1", "band_hz": list(band_hz)},
        "results": results,
    }
    save_json(out, artifacts_dir(cfg) / "metrics" / "day1_optical_flow_logo.json")

    for label, r in results.items():
        cm, cmed = r["const_baseline"]["mean_std"], r["const_baseline"]["median"]
        fm, fmed = r["flow_spectral"]["mean_std"], r["flow_spectral"]["median"]
        print(f"\n=== FENETRE {label} (beats const: {r['beats_const_folds']}/{r['total_folds']} folds) ===")
        print(f"  Const baseline : MAE={cm['mae_bpm']['mean']:.2f}+/-{cm['mae_bpm']['std']:.2f} (med={cmed['mae_bpm']:.2f}) | RMSE={cm['rmse_bpm']['mean']:.2f}+/-{cm['rmse_bpm']['std']:.2f} (med={cmed['rmse_bpm']:.2f})")
        print(f"  Flow spectral  : MAE={fm['mae_bpm']['mean']:.2f}+/-{fm['mae_bpm']['std']:.2f} (med={fmed['mae_bpm']:.2f}) | RMSE={fm['rmse_bpm']['mean']:.2f}+/-{fm['rmse_bpm']['std']:.2f} (med={fmed['rmse_bpm']:.2f}) | Pearson={fm['pearson']['mean']:.3f}+/-{fm['pearson']['std']:.3f} (med={fmed['pearson']:.3f})")
        print(f"  Null Pearson   : median={r['null_pearson']['median']}, p95={r['null_pearson']['p95']}")
        for cf, ff in zip(r["const_baseline"]["folds"], r["flow_spectral"]["folds"]):
            print(f"    Fold {ff['fold']} {ff['test_group']:14s} (n={ff['n_valid']:4d}): const_MAE={cf['mae_bpm']:.2f} | flow_MAE={ff['mae_bpm']:.2f} | flow_RMSE={ff['rmse_bpm']:.2f} | r={ff['pearson'] if ff['pearson'] is not None else float('nan'):+.3f} | beat={ff['beats_const_mae']}")


if __name__ == "__main__":
    main()
