"""Amelioration de l'estimateur spectral sans entrainement (30 s, protocole LOGO imbrique).

1. Indice de confiance : part d'energie spectrale dans +/-0,05 Hz autour du pic / bande [0,25 ; 0,75] Hz.
2. Mouvement global : energie du flux moyen (ux, uy) hors bande respiratoire (< 0,25 Hz ou > 0,75 Hz).
3. Seuils calibres UNIQUEMENT par validation croisee interne aux 5 groupes d'entrainement (LOGO imbrique).
4. Repli : derniere estimation fiable de la video, sinon mediane du train.
5. Lissage : mediane sur 3 puis 5 fenetres consecutives (compare les deux).
6. Metriques : par fold (nb videos, nb fenetres, taux retenu, MAE, RMSE, Pearson), moy +/- std, mediane,
   MAE/Pearson pooles, IC 95 % bootstrap PAR VIDEO (1000 tirages).
7. Analyse des erreurs > 10 resp/min sur GRP_S013_JUN (harmoniques x2, /2, ou non-harmonique).
"""
import argparse

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd

from nannycare.config import artifacts_dir, load_config, processed_dir, save_json
from nannycare.evaluation.logo import make_logo_folds, summarize_logo_metrics
from nannycare.evaluation.metrics import rate_error_metrics
from nannycare.signal_utils import bandpass


def analyze_flow_window(flow_win: np.ndarray, fs: float = 4.0, band_hz=(0.25, 0.75), roi_frac: float = 0.5):
    """Retourne (raw_bpm, confidence, motion_oob_energy) pour une fenetre de flux optique (T, H, W, 2)."""
    _, h, w, _ = flow_win.shape
    r0, r1 = int(h * (0.5 - roi_frac / 2)), int(h * (0.5 + roi_frac / 2))
    c0, c1 = int(w * (0.5 - roi_frac / 2)), int(w * (0.5 + roi_frac / 2))
    v = flow_win[:, r0:r1, c0:c1, :].astype(np.float64).mean(axis=(1, 2))  # (T, 2)
    vc = v - v.mean(axis=0, keepdims=True)
    n = len(vc)
    if n < 16 or np.linalg.norm(vc) < 1e-12:
        return float("nan"), 0.0, 0.0

    # Indicateur de mouvement global : energie du flux moyen (ux, uy) HORS bande respiratoire [0.25, 0.75] Hz
    win = np.hanning(n)
    nfft = 4096
    freqs = np.fft.rfftfreq(nfft, d=1.0 / fs)
    px = np.abs(np.fft.rfft(vc[:, 0] * win, nfft)) ** 2
    py = np.abs(np.fft.rfft(vc[:, 1] * win, nfft)) ** 2
    p_tot = (px + py) / (np.sum(win ** 2) * n)
    oob_mask = (freqs > 0.0) & ((freqs < band_hz[0]) | (freqs > band_hz[1]))
    motion_oob = float(p_tot[oob_mask].sum())

    # Signal 1D : projection PCA PC1 -> bande passante -> pic spectral + confiance +/-0.05 Hz
    _, _, vt = np.linalg.svd(vc, full_matrices=False)
    sig = vc @ vt[0]
    sig_bp = bandpass(sig, fs, band_hz)
    xs = (sig_bp - sig_bp.mean()) * win
    spec = np.abs(np.fft.rfft(xs, nfft)) ** 2
    in_mask = (freqs >= band_hz[0]) & (freqs <= band_hz[1])
    e_band = float(spec[in_mask].sum())
    if e_band <= 1e-18:
        return float("nan"), 0.0, motion_oob
    idx = np.where(in_mask)[0]
    k = int(idx[np.argmax(spec[idx])])
    delta = 0.0
    if 0 < k < spec.size - 1:
        a, b, c = spec[k - 1], spec[k], spec[k + 1]
        den = a - 2 * b + c
        if den != 0:
            delta = float(np.clip(0.5 * (a - c) / den, -1.0, 1.0))
    f_peak = float((k + delta) * (fs / nfft))
    peak_mask = in_mask & (np.abs(freqs - f_peak) <= 0.05)
    conf = float(spec[peak_mask].sum() / e_band)
    return 60.0 * f_peak, conf, motion_oob


def apply_fallback_and_smooth(df_sub: pd.DataFrame, conf_thr: float, motion_thr: float,
                              train_median: float, smooth_k: int) -> tuple[np.ndarray, np.ndarray]:
    """Applique la regle de repli chronologique par video puis lissage median sur smooth_k fenetres."""
    preds = np.empty(len(df_sub), dtype=np.float64)
    accepted = np.zeros(len(df_sub), dtype=bool)
    pos_map = {orig_i: pos for pos, orig_i in enumerate(df_sub.index)}

    for _, g in df_sub.groupby("recording_id", sort=False):
        g = g.sort_values("start_frame")
        raw_vals = g["raw_bpm"].to_numpy()
        confs = g["conf"].to_numpy()
        mots = g["motion_oob"].to_numpy()
        orig_idx = g.index.to_numpy()

        est = np.empty(len(g), dtype=np.float64)
        acc = np.zeros(len(g), dtype=bool)
        last_ok = None
        for i in range(len(g)):
            ok = bool(np.isfinite(raw_vals[i]) and (confs[i] >= conf_thr) and (mots[i] <= motion_thr))
            acc[i] = ok
            if ok:
                est[i] = raw_vals[i]
                last_ok = raw_vals[i]
            else:
                est[i] = last_ok if last_ok is not None else train_median

        if smooth_k > 1:
            sm = np.empty_like(est)
            for i in range(len(est)):
                sm[i] = float(np.median(est[max(0, i - smooth_k + 1):i + 1]))
            est = sm

        for oi, pv, av in zip(orig_idx, est, acc):
            p = pos_map[oi]
            preds[p] = pv
            accepted[p] = av
    return preds, accepted


def video_cluster_bootstrap(df_eval: pd.DataFrame, preds: np.ndarray, n_boot: int = 1000, seed: int = 42) -> dict:
    """Intervalle de confiance 95 % par bootstrap PAR VIDEO (respecte le chevauchement des fenetres)."""
    rng = np.random.default_rng(seed)
    tmp = df_eval[["recording_id", "ref_bpm"]].copy()
    tmp["pred"] = preds
    groups = [g[["ref_bpm", "pred"]].to_numpy() for _, g in tmp.groupby("recording_id")]
    n_vid = len(groups)
    maes, rmses, pears = [], [], []
    for _ in range(n_boot):
        draw_idx = rng.integers(0, n_vid, size=n_vid)
        arr = np.vstack([groups[i] for i in draw_idx])
        r, p = arr[:, 0], arr[:, 1]
        e = p - r
        maes.append(float(np.abs(e).mean()))
        rmses.append(float(np.sqrt((e ** 2).mean())))
        if np.std(p) > 1e-6 and np.std(r) > 1e-6:
            pears.append(float(np.corrcoef(p, r)[0, 1]))
    return {
        "n_videos": n_vid, "n_boot": n_boot,
        "mae_ci95": [round(float(np.percentile(maes, 2.5)), 3), round(float(np.percentile(maes, 97.5)), 3)],
        "rmse_ci95": [round(float(np.percentile(rmses, 2.5)), 3), round(float(np.percentile(rmses, 97.5)), 3)],
        "pearson_ci95": [round(float(np.percentile(pears, 2.5)), 3), round(float(np.percentile(pears, 97.5)), 3)] if pears else None,
    }


def nested_logo_eval(wdf: pd.DataFrame, folds: list[dict], smooth_k: int,
                     conf_grid=(0.0, 0.20, 0.30, 0.40, 0.50, 0.60),
                     mot_q_grid=(1.0, 0.95, 0.90, 0.80, 0.70), seed: int = 42) -> dict:
    """LOGO imbrique : seuils (conf_thr, motion_q) choisis uniquement sur les 5 groupes d'entrainement."""
    valid_df = wdf[wdf["ref_valid"]].copy().reset_index(drop=True)
    pooled_preds = np.full(len(valid_df), np.nan, dtype=np.float64)
    pooled_acc = np.zeros(len(valid_df), dtype=bool)
    fold_rows = []
    beats = 0

    for f in folds:
        tg = f["test_group"]
        outer_tr = valid_df[valid_df["subject_id"] != tg]
        outer_te = valid_df[valid_df["subject_id"] == tg]
        inner_groups = sorted(outer_tr["subject_id"].unique())

        # Validation croisee interne sur les 5 groupes de outer_tr
        best_score = float("inf")
        best_cfg = (0.0, 1.0)
        for c_thr in conf_grid:
            for m_q in mot_q_grid:
                inner_maes = []
                for ig in inner_groups:
                    in_tr = outer_tr[outer_tr["subject_id"] != ig]
                    in_va = outer_tr[outer_tr["subject_id"] == ig]
                    in_med = float(in_tr["ref_bpm"].median())
                    m_thr = float(np.quantile(in_tr["motion_oob"], m_q)) if m_q < 1.0 else float("inf")
                    p_va, _ = apply_fallback_and_smooth(in_va, c_thr, m_thr, in_med, smooth_k)
                    inner_maes.append(float(np.abs(p_va - in_va["ref_bpm"].to_numpy()).mean()))
                score = float(np.mean(inner_maes))
                if score < best_score:
                    best_score = score
                    best_cfg = (c_thr, m_q)

        # Gel des seuils sur outer_tr et evaluation UNIQUE sur outer_te
        c_star, mq_star = best_cfg
        out_med = float(outer_tr["ref_bpm"].median())
        m_star = float(np.quantile(outer_tr["motion_oob"], mq_star)) if mq_star < 1.0 else float("inf")
        p_te, acc_te = apply_fallback_and_smooth(outer_te, c_star, m_star, out_med, smooth_k)

        pooled_preds[outer_te.index.to_numpy()] = p_te
        pooled_acc[outer_te.index.to_numpy()] = acc_te

        ref_te = outer_te["ref_bpm"].to_numpy()
        const_mae = float(np.abs(out_med - ref_te).mean())
        met = rate_error_metrics(p_te, ref_te, np.ones(len(ref_te)))
        beat = bool(met["mae_bpm"] < const_mae)
        if beat:
            beats += 1

        fold_rows.append({
            "fold": f["fold"], "test_group": tg,
            "n_videos": int(outer_te["recording_id"].nunique()),
            "n_windows": int(len(outer_te)),
            "selected_conf_thr": c_star, "selected_motion_q": mq_star,
            "selected_motion_thr": None if np.isinf(m_star) else round(m_star, 6),
            "inner_cv_mae": round(best_score, 3),
            "accepted_rate": round(float(acc_te.mean()), 4),
            "const_mae": round(const_mae, 3),
            "beats_const_mae": beat,
            **met,
        })

    # Pooled metrics + video-cluster bootstrap CI
    ref_all = valid_df["ref_bpm"].to_numpy()
    pooled_met = rate_error_metrics(pooled_preds, ref_all, np.ones(len(ref_all)))
    pooled_met["accepted_rate"] = round(float(pooled_acc.mean()), 4)
    boot = video_cluster_bootstrap(valid_df, pooled_preds, n_boot=1000, seed=seed)

    meds = {}
    for k in ("mae_bpm", "rmse_bpm", "pearson", "within_3bpm", "within_5bpm", "accepted_rate"):
        vals = [r[k] for r in fold_rows if r.get(k) is not None and np.isfinite(r[k])]
        meds[k] = round(float(np.median(vals)), 3) if vals else None

    return {
        "smooth_k": smooth_k,
        "beats_const_folds": beats, "total_folds": len(folds),
        "folds": fold_rows,
        "mean_std": summarize_logo_metrics(fold_rows),
        "median": meds,
        "pooled": pooled_met,
        "video_bootstrap_95ci": boot,
        "pooled_preds": pooled_preds,
        "pooled_acc": pooled_acc,
    }


def classify_harmonic(pred: float, ref: float) -> str:
    if not (np.isfinite(pred) and np.isfinite(ref) and ref > 0):
        return "invalide"
    ratio = pred / ref
    if abs(pred - 2.0 * ref) <= 3.0 or (1.85 <= ratio <= 2.15):
        return "harmonique_x2"
    if abs(pred - 0.5 * ref) <= 3.0 or (0.45 <= ratio <= 0.55):
        return "sous_harmonique_/2"
    return "non_harmonique"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/air400_real.yaml")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    cfg = load_config(args.config)
    pdir = processed_dir(cfg)
    flow_dir = pdir / "optical_flow_112"
    w30 = pd.read_csv(pdir / "windows_flow_30s.csv")

    # 1. Extract confidence & out-of-band motion for every 30 s window
    raw_bpms, confs, mots = np.empty(len(w30)), np.empty(len(w30)), np.empty(len(w30))
    for rid, g in w30.groupby("recording_id", sort=False):
        flow = np.load(flow_dir / f"{rid}.npy", mmap_mode="r")
        for idx, row in g.iterrows():
            s, e = int(row["start_frame"]), int(row["end_frame"])
            bpm, c, m = analyze_flow_window(flow[s:e], fs=4.0, band_hz=(0.25, 0.75), roi_frac=0.5)
            raw_bpms[idx], confs[idx], mots[idx] = bpm, c, m
    w30["raw_bpm"] = raw_bpms
    w30["conf"] = confs
    w30["motion_oob"] = mots

    valid_df = w30[w30["ref_valid"]].copy().reset_index(drop=True)
    folds = make_logo_folds(valid_df, ambiguous_groups=set(valid_df["subject_id"].unique()), include_ambiguous=True)

    # Pooled & bootstrap CI for baseline constant and raw Day 1 spectral (for fair side-by-side comparison)
    const_pooled_preds = np.empty(len(valid_df))
    for f in folds:
        tg = f["test_group"]
        med = float(valid_df.loc[valid_df["subject_id"] != tg, "ref_bpm"].median())
        const_pooled_preds[valid_df["subject_id"] == tg] = med
    const_pooled = rate_error_metrics(const_pooled_preds, valid_df["ref_bpm"].to_numpy(), np.ones(len(valid_df)))
    const_boot = video_cluster_bootstrap(valid_df, const_pooled_preds, 1000, args.seed)

    raw_pooled = rate_error_metrics(valid_df["raw_bpm"].to_numpy(), valid_df["ref_bpm"].to_numpy(), np.ones(len(valid_df)))
    raw_boot = video_cluster_bootstrap(valid_df, valid_df["raw_bpm"].to_numpy(), 1000, args.seed)

    # Nested LOGO for smooth_k = 1 (repli seul), 3, and 5
    res_by_k = {}
    for k in (1, 3, 5):
        r = nested_logo_eval(w30, folds, smooth_k=k, seed=args.seed)
        res_by_k[f"smooth_{k}"] = r

    # 7. Error analysis on GRP_S013_JUN (errors > 10 resp/min) — raw spectral AND smooth_3 / smooth_5
    s13 = valid_df[valid_df["subject_id"] == "GRP_S013_JUN"].copy()
    s13["pred_raw"] = s13["raw_bpm"]
    s13["err_raw"] = np.abs(s13["pred_raw"] - s13["ref_bpm"])
    s13["harmonic_raw"] = [classify_harmonic(p, r) for p, r in zip(s13["pred_raw"], s13["ref_bpm"])]
    s13["pred_s3"] = res_by_k["smooth_3"]["pooled_preds"][s13.index.to_numpy()]
    s13["err_s3"] = np.abs(s13["pred_s3"] - s13["ref_bpm"])
    s13["harmonic_s3"] = [classify_harmonic(p, r) for p, r in zip(s13["pred_s3"], s13["ref_bpm"])]
    s13["pred_s5"] = res_by_k["smooth_5"]["pooled_preds"][s13.index.to_numpy()]
    s13["err_s5"] = np.abs(s13["pred_s5"] - s13["ref_bpm"])
    s13["harmonic_s5"] = [classify_harmonic(p, r) for p, r in zip(s13["pred_s5"], s13["ref_bpm"])]

    err_raw_gt10 = s13[s13["err_raw"] > 10.0][
        ["recording_id", "start_sec", "end_sec", "ref_bpm", "pred_raw", "err_raw", "conf", "motion_oob", "harmonic_raw"]
    ].sort_values(["recording_id", "start_sec"])
    err_s3_gt10 = s13[s13["err_s3"] > 10.0][
        ["recording_id", "start_sec", "end_sec", "ref_bpm", "pred_s3", "err_s3", "conf", "motion_oob", "harmonic_s3"]
    ].sort_values(["recording_id", "start_sec"])
    err_s5_gt10 = s13[s13["err_s5"] > 10.0][
        ["recording_id", "start_sec", "end_sec", "ref_bpm", "pred_s5", "err_s5", "conf", "motion_oob", "harmonic_s5"]
    ].sort_values(["recording_id", "start_sec"])

    mdir = artifacts_dir(cfg) / "metrics"
    err_raw_gt10.to_csv(mdir / "grp_s013_jun_errors_gt10_raw.csv", index=False)
    err_s3_gt10.to_csv(mdir / "grp_s013_jun_errors_gt10_smooth3.csv", index=False)
    err_s5_gt10.to_csv(mdir / "grp_s013_jun_errors_gt10_smooth5.csv", index=False)

    s13_summary = {
        "n_windows_total": int(len(s13)),
        "n_videos_total": int(s13["recording_id"].nunique()),
        "raw_gt10": {
            "n_windows": int(len(err_raw_gt10)),
            "pct_windows": round(float(len(err_raw_gt10) / len(s13) * 100), 1),
            "n_videos_affected": int(err_raw_gt10["recording_id"].nunique()),
            "harmonic_counts": err_raw_gt10["harmonic_raw"].value_counts().to_dict(),
        },
        "smooth3_gt10": {
            "n_windows": int(len(err_s3_gt10)),
            "pct_windows": round(float(len(err_s3_gt10) / len(s13) * 100), 1),
            "n_videos_affected": int(err_s3_gt10["recording_id"].nunique()),
            "harmonic_counts": err_s3_gt10["harmonic_s3"].value_counts().to_dict(),
        },
        "smooth5_gt10": {
            "n_windows": int(len(err_s5_gt10)),
            "pct_windows": round(float(len(err_s5_gt10) / len(s13) * 100), 1),
            "n_videos_affected": int(err_s5_gt10["recording_id"].nunique()),
            "harmonic_counts": err_s5_gt10["harmonic_s5"].value_counts().to_dict(),
        },
    }

    # Strip numpy arrays before JSON dump
    clean_res = {k: {kk: vv for kk, vv in v.items() if kk not in ("pooled_preds", "pooled_acc")}
                 for k, v in res_by_k.items()}
    payload = {
        "window_sec": 30.0, "stride_sec": 5.0, "fps": 4.0,
        "const_baseline_pooled": const_pooled, "const_baseline_bootstrap95": const_boot,
        "raw_spectral_pooled": raw_pooled, "raw_spectral_bootstrap95": raw_boot,
        "nested_logo": clean_res,
        "grp_s013_jun_errors_gt10": s13_summary,
    }
    save_json(payload, mdir / "spectral_v2_nested_logo_30s.json")

    print("=== POOLED & VIDEO BOOTSTRAP 95% CI (30 s, 374 videos, 2568 windows) ===")
    print(f"  Const baseline : pooled MAE={const_pooled['mae_bpm']:.2f} (CI95 {const_boot['mae_ci95']}) | RMSE={const_pooled['rmse_bpm']:.2f}")
    print(f"  Raw Day1 flow  : pooled MAE={raw_pooled['mae_bpm']:.2f} (CI95 {raw_boot['mae_ci95']}) | r={raw_pooled['pearson']:.3f} (CI95 {raw_boot['pearson_ci95']})")
    for name, r in clean_res.items():
        ms, md, po, bt = r["mean_std"], r["median"], r["pooled"], r["video_bootstrap_95ci"]
        print(f"\n=== {name} (beats const: {r['beats_const_folds']}/{r['total_folds']} folds) ===")
        print(f"  Fold mean+/-std: MAE={ms['mae_bpm']['mean']:.2f}+/-{ms['mae_bpm']['std']:.2f} (med={md['mae_bpm']:.2f}) | RMSE={ms['rmse_bpm']['mean']:.2f}+/-{ms['rmse_bpm']['std']:.2f} (med={md['rmse_bpm']:.2f}) | r={ms['pearson']['mean']:.3f}+/-{ms['pearson']['std']:.3f} (med={md['pearson']:.3f}) | acc_med={md['accepted_rate']*100:.1f}%")
        print(f"  Pooled (2568)  : MAE={po['mae_bpm']:.2f} (CI95 {bt['mae_ci95']}) | RMSE={po['rmse_bpm']:.2f} (CI95 {bt['rmse_ci95']}) | r={po['pearson']:.3f} (CI95 {bt['pearson_ci95']}) | acc={po['accepted_rate']*100:.1f}%")
        for fr in r["folds"]:
            print(f"    Fold {fr['fold']} {fr['test_group']:14s} (vid={fr['n_videos']:3d}, win={fr['n_windows']:4d}, acc={fr['accepted_rate']*100:5.1f}%, c*={fr['selected_conf_thr']:.2f}, mq*={fr['selected_motion_q']:.2f}): const={fr['const_mae']:.2f} | MAE={fr['mae_bpm']:.2f} | RMSE={fr['rmse_bpm']:.2f} | r={fr['pearson'] if fr['pearson'] is not None else float('nan'):+.3f} | beat={fr['beats_const_mae']}")
    print("\n=== GRP_S013_JUN ERRORS > 10 resp/min ===")
    print(" ", s13_summary)


if __name__ == "__main__":
    main()
