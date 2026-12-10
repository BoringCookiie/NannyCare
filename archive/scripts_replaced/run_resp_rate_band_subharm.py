"""Test hypothese bande adaptative (p1-p99 +/- 20 % du train) + test sous-harmonique f -> f/2.

Protocole LOGO imbrique (30 s, pas 5 s, 4 Hz) sur les 6 groupes de session (AMBIGU),
AUCUN reglage sur le test, AUCUN entrainement reseau.
Version vectorisee (memes calculs exacts, ~10 s sur 2 568 fenetres).
"""
import argparse

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd

from nannycare.config import artifacts_dir, load_config, processed_dir, save_json
from nannycare.evaluation.logo import make_logo_folds, summarize_logo_metrics
from nannycare.evaluation.metrics import rate_error_metrics
from nannycare.models.spectral_flow import compute_adaptive_band_hz, _refine_peak_freq
from nannycare.signal_utils import bandpass


def precompute_mean_flows(valid_df: pd.DataFrame, flow_dir, roi_frac: float = 0.5):
    """Precalcule une seule fois (ux(t), uy(t)), sig_1d_pca et p_tot(f) pour chaque fenetre."""
    n_win = len(valid_df)
    sigs = [None] * n_win
    p_tots = np.empty((n_win, 2049), dtype=np.float32)  # rfftfreq(4096) -> 2049 bins
    win = np.hanning(120)
    win_norm = float(np.sum(win ** 2) * 120)
    for rid, g in valid_df.groupby("recording_id", sort=False):
        flow = np.load(flow_dir / f"{rid}.npy", mmap_mode="r")
        _, h, w, _ = flow.shape
        r0, r1 = int(h * (0.5 - roi_frac / 2)), int(h * (0.5 + roi_frac / 2))
        c0, c1 = int(w * (0.5 - roi_frac / 2)), int(w * (0.5 + roi_frac / 2))
        roi_mean = flow[:, r0:r1, c0:c1, :].astype(np.float64).mean(axis=(1, 2))  # (N_frames, 2)
        for idx, row in g.iterrows():
            s, e = int(row["start_frame"]), int(row["end_frame"])
            v = roi_mean[s:e]
            vc = v - v.mean(axis=0, keepdims=True)
            n = len(vc)
            w_arr = win if n == 120 else np.hanning(n)
            wn = win_norm if n == 120 else float(np.sum(w_arr ** 2) * n)
            px = np.abs(np.fft.rfft(vc[:, 0] * w_arr, 4096)) ** 2
            py = np.abs(np.fft.rfft(vc[:, 1] * w_arr, 4096)) ** 2
            p_tots[idx] = ((px + py) / wn).astype(np.float32)
            if np.linalg.norm(vc) < 1e-12:
                sigs[idx] = np.zeros(n, dtype=np.float64)
            else:
                _, _, vt = np.linalg.svd(vc, full_matrices=False)
                sigs[idx] = vc @ vt[0]
    return sigs, p_tots


def band_spectral_summary(indices: np.ndarray, sigs, p_tots: np.ndarray, band_hz, fs: float = 4.0):
    """Calcule en 1 passe : (bpm_peak, conf_peak, bpm_half, conf_half, ratio_half, motion_oob)."""
    nfft = 4096
    df = fs / nfft
    freqs = np.fft.rfftfreq(nfft, d=1.0 / fs)
    in_mask = (freqs >= band_hz[0]) & (freqs <= band_hz[1])
    oob_mask = (freqs > 0.0) & ((freqs < band_hz[0]) | (freqs > band_hz[1]))
    in_idx = np.where(in_mask)[0]

    m = len(indices)
    bpm_p = np.full(m, np.nan)
    conf_p = np.zeros(m)
    bpm_h = np.full(m, np.nan)
    conf_h = np.zeros(m)
    ratio_h = np.zeros(m)
    oob = p_tots[indices][:, oob_mask].sum(axis=1).astype(np.float64)

    win120 = np.hanning(120)
    for pos, idx in enumerate(indices):
        sig = sigs[idx]
        if sig.size < 16 or np.std(sig) < 1e-12:
            continue
        sb = bandpass(sig, fs, band_hz)
        w = win120 if sb.size == 120 else np.hanning(sb.size)
        spec = np.abs(np.fft.rfft((sb - sb.mean()) * w, nfft)) ** 2
        e_band = float(spec[in_mask].sum())
        if e_band <= 1e-18:
            continue
        kp = int(in_idx[np.argmax(spec[in_idx])])
        fp = _refine_peak_freq(spec, kp, df)
        ep = float(spec[in_mask & (np.abs(freqs - fp) <= 0.05)].sum())
        bpm_p[pos] = 60.0 * fp
        conf_p[pos] = ep / e_band

        fh_t = 0.5 * fp
        if fh_t >= band_hz[0]:
            hm = in_mask & (np.abs(freqs - fh_t) <= 0.05)
            if hm.any():
                eh = float(spec[hm].sum())
                ratio_h[pos] = eh / max(ep, 1e-18)
                h_idx = np.where(hm)[0]
                kh = int(h_idx[np.argmax(spec[h_idx])])
                fh = _refine_peak_freq(spec, kh, df)
                bpm_h[pos] = 60.0 * fh
                conf_h[pos] = float(spec[in_mask & (np.abs(freqs - fh) <= 0.05)].sum()) / e_band
    return bpm_p, conf_p, bpm_h, conf_h, ratio_h, oob


def pick_subharm(bpm_p, conf_p, bpm_h, conf_h, ratio_h, subharm_ratio):
    if subharm_ratio is None or subharm_ratio > 1.0:
        return bpm_p.copy(), conf_p.copy(), np.zeros(len(bpm_p), dtype=bool)
    use_h = np.isfinite(bpm_h) & (ratio_h >= subharm_ratio)
    b = np.where(use_h, bpm_h, bpm_p)
    c = np.where(use_h, conf_h, conf_p)
    return b, c, use_h


def make_rec_slices(df_sub: pd.DataFrame):
    """Pre-calcule les listes d'indices locaux tries chronologiquement par video."""
    pos_map = {orig_i: pos for pos, orig_i in enumerate(df_sub.index)}
    slices = []
    for _, g in df_sub.groupby("recording_id", sort=False):
        g = g.sort_values("start_frame")
        slices.append(np.array([pos_map[i] for i in g.index], dtype=np.int64))
    return slices


def fast_fallback_smooth3(slices, bpms, confs, mots, conf_thr, motion_thr, train_median, smooth_k: int = 3):
    preds = np.empty(len(bpms), dtype=np.float64)
    accepted = np.zeros(len(bpms), dtype=bool)
    ok_all = np.isfinite(bpms) & (confs >= conf_thr) & (mots <= motion_thr)
    for pos in slices:
        est = np.empty(len(pos), dtype=np.float64)
        last_ok = None
        for i, p in enumerate(pos):
            if ok_all[p]:
                est[i] = bpms[p]
                last_ok = bpms[p]
            else:
                est[i] = last_ok if last_ok is not None else train_median
        if smooth_k == 3 and len(est) >= 1:
            sm = np.empty_like(est)
            for i in range(len(est)):
                if i == 0:
                    sm[i] = est[0]
                elif i == 1:
                    sm[i] = 0.5 * (est[0] + est[1])
                else:
                    a, b, c = est[i - 2], est[i - 1], est[i]
                    sm[i] = a + b + c - min(a, b, c) - max(a, b, c)
            est = sm
        preds[pos] = est
        accepted[pos] = ok_all[pos]
    return preds, accepted


def paired_video_bootstrap(df_eval: pd.DataFrame, preds: np.ndarray, const_preds: np.ndarray,
                           n_boot: int = 1000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    tmp = pd.DataFrame({
        "recording_id": df_eval["recording_id"].to_numpy(),
        "ref": df_eval["ref_bpm"].to_numpy(),
        "pred": preds,
        "const": const_preds,
    })
    groups = [g[["ref", "pred", "const"]].to_numpy() for _, g in tmp.groupby("recording_id")]
    n_vid = len(groups)
    maes, pears, deltas = [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n_vid, size=n_vid)
        arr = np.vstack([groups[i] for i in idx])
        r, p, c = arr[:, 0], arr[:, 1], arr[:, 2]
        m_p = float(np.abs(p - r).mean())
        m_c = float(np.abs(c - r).mean())
        maes.append(m_p)
        deltas.append(m_p - m_c)
        if np.std(p) > 1e-6 and np.std(r) > 1e-6:
            pears.append(float(np.corrcoef(p, r)[0, 1]))
    d_lo, d_hi = float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))
    p_lo, p_hi = (float(np.percentile(pears, 2.5)), float(np.percentile(pears, 97.5))) if pears else (None, None)
    return {
        "n_videos": n_vid, "n_boot": n_boot,
        "mae_ci95": [round(float(np.percentile(maes, 2.5)), 3), round(float(np.percentile(maes, 97.5)), 3)],
        "pearson_ci95": [round(p_lo, 3), round(p_hi, 3)] if p_lo is not None else None,
        "delta_mae_point": round(float(np.abs(preds - tmp["ref"].to_numpy()).mean() - np.abs(const_preds - tmp["ref"].to_numpy()).mean()), 3),
        "delta_mae_ci95": [round(d_lo, 3), round(d_hi, 3)],
        "delta_ci_contains_zero": bool(d_lo <= 0.0 <= d_hi),
        "pearson_ci_excludes_zero_pos": bool(p_lo is not None and p_lo > 0.0),
    }


def compute_exact_pearson_nulls(df_eval: pd.DataFrame, preds: np.ndarray, folds: list[dict],
                                n_perm: int = 1000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    tmp = pd.DataFrame({
        "recording_id": df_eval["recording_id"].to_numpy(),
        "subject_id": df_eval["subject_id"].to_numpy(),
        "ref": df_eval["ref_bpm"].to_numpy(),
        "pred": preds,
    })
    by_fold = {}
    for f in folds:
        g = tmp[tmp["subject_id"] == f["test_group"]]
        by_fold[f["test_group"]] = [vg[["ref", "pred"]].to_numpy() for _, vg in g.groupby("recording_id")]

    single_fold_null, mean_6folds_null, pooled_null = [], [], []
    for _ in range(n_perm):
        fold_rs, all_p, all_r = [], [], []
        for tg, vids in by_fold.items():
            perm = rng.permutation(len(vids))
            ps, rs = [], []
            for i, j in enumerate(perm):
                m = min(len(vids[i]), len(vids[j]))
                ps.append(vids[i][:m, 1])
                rs.append(vids[j][:m, 0])
            p_f, r_f = np.concatenate(ps), np.concatenate(rs)
            if np.std(p_f) > 1e-6 and np.std(r_f) > 1e-6:
                rf = float(np.corrcoef(p_f, r_f)[0, 1])
                fold_rs.append(rf)
                single_fold_null.append(rf)
            all_p.append(p_f)
            all_r.append(r_f)
        if len(fold_rs) == len(folds):
            mean_6folds_null.append(float(np.mean(fold_rs)))
        pa, ra = np.concatenate(all_p), np.concatenate(all_r)
        if np.std(pa) > 1e-6 and np.std(ra) > 1e-6:
            pooled_null.append(float(np.corrcoef(pa, ra)[0, 1]))

    def st(a):
        arr = np.asarray(a, dtype=np.float64)
        return {"median": round(float(np.median(arr)), 3), "p95": round(float(np.percentile(arr, 95)), 3), "n": int(len(arr))}

    return {"single_fold": st(single_fold_null), "mean_6folds": st(mean_6folds_null), "pooled": st(pooled_null)}


def summarize_variant(valid_df: pd.DataFrame, preds: np.ndarray, acc: np.ndarray, const_preds: np.ndarray,
                      folds: list[dict], extra_fold_info: dict, seed: int = 42) -> dict:
    fold_rows = []
    for f in folds:
        tg = f["test_group"]
        m = (valid_df["subject_id"] == tg).to_numpy()
        ref = valid_df.loc[m, "ref_bpm"].to_numpy()
        p, c = preds[m], const_preds[m]
        met = rate_error_metrics(p, ref, np.ones(len(ref)))
        c_mae = float(np.abs(c - ref).mean())
        fold_rows.append({
            "fold": f["fold"], "test_group": tg,
            "n_videos": int(valid_df.loc[m, "recording_id"].nunique()),
            "n_windows": int(m.sum()),
            "fallback_rate": round(float(1.0 - acc[m].mean()), 4),
            "const_mae": round(c_mae, 3),
            "beats_const_mae": bool(met["mae_bpm"] < c_mae),
            **extra_fold_info.get(tg, {}),
            **met,
        })

    def block(sub_rows, sub_mask):
        ms = summarize_logo_metrics(sub_rows)
        med = {}
        for k in ("mae_bpm", "rmse_bpm", "pearson", "within_3bpm", "within_5bpm", "fallback_rate"):
            vals = [r[k] for r in sub_rows if r.get(k) is not None and np.isfinite(r[k])]
            med[k] = round(float(np.median(vals)), 3) if vals else None
        ref_s = valid_df.loc[sub_mask, "ref_bpm"].to_numpy()
        po = rate_error_metrics(preds[sub_mask], ref_s, np.ones(len(ref_s)))
        po["fallback_rate"] = round(float(1.0 - acc[sub_mask].mean()), 4)
        boot = paired_video_bootstrap(valid_df.loc[sub_mask], preds[sub_mask], const_preds[sub_mask], 1000, seed)
        return {
            "beats_const_folds": int(sum(r["beats_const_mae"] for r in sub_rows)),
            "total_folds": len(sub_rows),
            "mean_std": ms, "median": med, "pooled": po, "paired_bootstrap_95ci": boot,
        }

    all_mask = np.ones(len(valid_df), dtype=bool)
    indep_mask = (valid_df["subject_id"] != "GRP_S013_JUN").to_numpy()
    indep_rows = [r for r in fold_rows if r["test_group"] != "GRP_S013_JUN"]
    return {
        "folds": fold_rows,
        "all_6_folds": block(fold_rows, all_mask),
        "indep_5_folds_excl_S013": block(indep_rows, indep_mask),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/air400_real.yaml")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    cfg = load_config(args.config)
    pdir = processed_dir(cfg)
    flow_dir = pdir / "optical_flow_112"
    w30 = pd.read_csv(pdir / "windows_flow_30s.csv")
    valid_df = w30[w30["ref_valid"]].copy().reset_index(drop=True)
    folds = make_logo_folds(valid_df, ambiguous_groups=set(valid_df["subject_id"].unique()), include_ambiguous=True)

    # 1. % references hors ancienne bande [15, 45] resp/min par groupe
    out_old_band = {}
    for grp, g in valid_df.groupby("subject_id"):
        r = g["ref_bpm"].to_numpy()
        out_old_band[grp] = {
            "n_windows": int(len(r)),
            "min_bpm": round(float(r.min()), 2), "max_bpm": round(float(r.max()), 2),
            "pct_below_15": round(float((r < 15.0).mean() * 100), 2),
            "pct_above_45": round(float((r > 45.0).mean() * 100), 2),
            "pct_outside_15_45": round(float(((r < 15.0) | (r > 45.0)).mean() * 100), 2),
        }

    sigs, p_tots = precompute_mean_flows(valid_df, flow_dir, roi_frac=0.5)
    all_idx = np.arange(len(valid_df))
    conf_grid = (0.0, 0.20, 0.30, 0.40, 0.50, 0.60)
    mot_q_grid = (1.0, 0.95, 0.90, 0.80)
    sub_grid = (0.15, 0.25, 0.35, 0.50, 0.65, 0.80, 1.01)

    const_preds = np.empty(len(valid_df))
    fold_bands = {}
    for f in folds:
        tg = f["test_group"]
        tr_m = (valid_df["subject_id"] != tg).to_numpy()
        const_preds[~tr_m] = float(valid_df.loc[tr_m, "ref_bpm"].median())
        b = compute_adaptive_band_hz(valid_df.loc[tr_m, "ref_bpm"].to_numpy(), fs=4.0, margin=0.20)
        fold_bands[tg] = {"band_hz": [round(b[0], 4), round(b[1], 4)],
                          "band_bpm": [round(b[0] * 60, 2), round(b[1] * 60, 2)]}

    # --- Variant A: Old band [0.25, 0.75] Hz ---
    old_bp, old_cp, _, _, _, old_m = band_spectral_summary(all_idx, sigs, p_tots, (0.25, 0.75))
    preds_old_fb = np.empty(len(valid_df))
    acc_old_fb = np.zeros(len(valid_df), dtype=bool)
    for f in folds:
        tg = f["test_group"]
        out_tr = valid_df[valid_df["subject_id"] != tg]
        out_te = valid_df[valid_df["subject_id"] == tg]
        inner_g = sorted(out_tr["subject_id"].unique())
        ic = []
        for ig in inner_g:
            itr = out_tr[out_tr["subject_id"] != ig]
            iva = out_tr[out_tr["subject_id"] == ig]
            ic.append((make_rec_slices(iva), iva["ref_bpm"].to_numpy(), float(itr["ref_bpm"].median()),
                       old_m[itr.index], old_bp[iva.index], old_cp[iva.index], old_m[iva.index]))
        best_s, best_p = float("inf"), (0.0, 1.0)
        for ct in conf_grid:
            for mq in mot_q_grid:
                imaes = []
                for sl, ref_v, imed, itrm, ivb, ivc, ivm in ic:
                    mthr = float(np.quantile(itrm, mq)) if mq < 1.0 else float("inf")
                    pv, _ = fast_fallback_smooth3(sl, ivb, ivc, ivm, ct, mthr, imed, 3)
                    imaes.append(float(np.abs(pv - ref_v).mean()))
                sc = float(np.mean(imaes))
                if sc < best_s:
                    best_s, best_p = sc, (ct, mq)
        ct, mq = best_p
        omed = float(out_tr["ref_bpm"].median())
        mthr = float(np.quantile(old_m[out_tr.index], mq)) if mq < 1.0 else float("inf")
        pt, at = fast_fallback_smooth3(make_rec_slices(out_te), old_bp[out_te.index], old_cp[out_te.index], old_m[out_te.index], ct, mthr, omed, 3)
        preds_old_fb[out_te.index], acc_old_fb[out_te.index] = pt, at

    # --- Variant B & C: New adaptive band + Sub-harmonic ---
    preds_new_nofb = np.empty(len(valid_df))
    preds_new_fb = np.empty(len(valid_df))
    acc_new_fb = np.zeros(len(valid_df), dtype=bool)
    preds_sub_nofb = np.empty(len(valid_df))
    preds_sub_fb = np.empty(len(valid_df))
    acc_sub_fb = np.zeros(len(valid_df), dtype=bool)
    extra_new_fb, extra_sub_nofb, extra_sub_fb = {}, {}, {}
    subharm_audit = {"n_corrected": 0, "n_improved": 0, "n_degraded": 0, "n_unchanged": 0, "by_fold": []}

    for f in folds:
        tg = f["test_group"]
        out_tr = valid_df[valid_df["subject_id"] != tg]
        out_te = valid_df[valid_df["subject_id"] == tg]
        te_slices = make_rec_slices(out_te)
        inner_g = sorted(out_tr["subject_id"].unique())
        outer_band = tuple(fold_bands[tg]["band_hz"])

        # Precompute inner folds (1 pass per inner fold!)
        ic = []
        for ig in inner_g:
            itr = out_tr[out_tr["subject_id"] != ig]
            iva = out_tr[out_tr["subject_id"] == ig]
            ib = compute_adaptive_band_hz(itr["ref_bpm"].to_numpy(), fs=4.0, margin=0.20)
            _, _, _, _, _, itrm = band_spectral_summary(itr.index.to_numpy(), sigs, p_tots, ib)
            ivbp, ivcp, ivbh, ivch, ivrh, ivm = band_spectral_summary(iva.index.to_numpy(), sigs, p_tots, ib)
            ic.append((make_rec_slices(iva), iva["ref_bpm"].to_numpy(), float(itr["ref_bpm"].median()),
                       itrm, ivbp, ivcp, ivbh, ivch, ivrh, ivm))

        # Outer features (1 pass!)
        _, _, _, _, _, tr_m = band_spectral_summary(out_tr.index.to_numpy(), sigs, p_tots, outer_band)
        te_bp, te_cp, te_bh, te_ch, te_rh, te_m = band_spectral_summary(out_te.index.to_numpy(), sigs, p_tots, outer_band)
        omed = float(out_tr["ref_bpm"].median())

        # B1: new band SANS repli
        preds_new_nofb[out_te.index] = te_bp

        # B2: new band AVEC repli + smooth 3
        best_s, best_p = float("inf"), (0.0, 1.0)
        for ct in conf_grid:
            for mq in mot_q_grid:
                imaes = []
                for sl, ref_v, imed, itrm, ivbp, ivcp, _, _, _, ivm in ic:
                    mthr = float(np.quantile(itrm, mq)) if mq < 1.0 else float("inf")
                    pv, _ = fast_fallback_smooth3(sl, ivbp, ivcp, ivm, ct, mthr, imed, 3)
                    imaes.append(float(np.abs(pv - ref_v).mean()))
                sc = float(np.mean(imaes))
                if sc < best_s:
                    best_s, best_p = sc, (ct, mq)
        ct, mq = best_p
        mthr = float(np.quantile(tr_m, mq)) if mq < 1.0 else float("inf")
        pt, at = fast_fallback_smooth3(te_slices, te_bp, te_cp, te_m, ct, mthr, omed, 3)
        preds_new_fb[out_te.index], acc_new_fb[out_te.index] = pt, at
        extra_new_fb[tg] = {"band_hz": list(outer_band), "c_star": ct, "mq_star": mq}

        # C1: new band + subharm SANS repli
        best_sr, best_sr_sc = 1.01, float("inf")
        for sr in sub_grid:
            imaes = []
            for _, ref_v, _, _, ivbp, ivcp, ivbh, ivch, ivrh, _ in ic:
                sb, _, _ = pick_subharm(ivbp, ivcp, ivbh, ivch, ivrh, sr)
                imaes.append(float(np.abs(sb - ref_v).mean()))
            sc = float(np.mean(imaes))
            if sc < best_sr_sc:
                best_sr_sc, best_sr = sc, sr
        te_sb, _, te_corr = pick_subharm(te_bp, te_cp, te_bh, te_ch, te_rh, best_sr)
        preds_sub_nofb[out_te.index] = te_sb
        extra_sub_nofb[tg] = {"band_hz": list(outer_band), "subharm_ratio_star": None if best_sr > 1.0 else best_sr}

        ref_te = out_te["ref_bpm"].to_numpy()
        eb, ea = np.abs(te_bp - ref_te), np.abs(te_sb - ref_te)
        nc = int(te_corr.sum())
        ni = int((te_corr & (ea < eb - 1e-6)).sum())
        nd = int((te_corr & (ea > eb + 1e-6)).sum())
        subharm_audit["n_corrected"] += nc
        subharm_audit["n_improved"] += ni
        subharm_audit["n_degraded"] += nd
        subharm_audit["n_unchanged"] += nc - ni - nd
        subharm_audit["by_fold"].append({
            "fold": f["fold"], "test_group": tg,
            "subharm_ratio_star": None if best_sr > 1.0 else best_sr,
            "n_corrected": nc, "n_improved": ni, "n_degraded": nd,
        })

        # C2: new band + subharm AVEC repli + smooth 3
        best_s3, best_p3 = float("inf"), (1.01, 0.0, 1.0)
        for sr in sub_grid:
            for ct in conf_grid:
                for mq in mot_q_grid:
                    imaes = []
                    for sl, ref_v, imed, itrm, ivbp, ivcp, ivbh, ivch, ivrh, ivm in ic:
                        sb, scv, _ = pick_subharm(ivbp, ivcp, ivbh, ivch, ivrh, sr)
                        mthr = float(np.quantile(itrm, mq)) if mq < 1.0 else float("inf")
                        pv, _ = fast_fallback_smooth3(sl, sb, scv, ivm, ct, mthr, imed, 3)
                        imaes.append(float(np.abs(pv - ref_v).mean()))
                    sc = float(np.mean(imaes))
                    if sc < best_s3:
                        best_s3, best_p3 = sc, (sr, ct, mq)
        sr3, ct3, mq3 = best_p3
        te_sb3, te_sc3, _ = pick_subharm(te_bp, te_cp, te_bh, te_ch, te_rh, sr3)
        mthr3 = float(np.quantile(tr_m, mq3)) if mq3 < 1.0 else float("inf")
        pt3, at3 = fast_fallback_smooth3(te_slices, te_sb3, te_sc3, te_m, ct3, mthr3, omed, 3)
        preds_sub_fb[out_te.index], acc_sub_fb[out_te.index] = pt3, at3
        extra_sub_fb[tg] = {"band_hz": list(outer_band), "subharm_ratio_star": None if sr3 > 1.0 else sr3,
                            "c_star": ct3, "mq_star": mq3}

    ones = np.ones(len(valid_df), dtype=bool)
    variants = {
        "old_band_no_fallback": summarize_variant(valid_df, old_bp, ones, const_preds, folds, {}, args.seed),
        "old_band_fb_smooth3": summarize_variant(valid_df, preds_old_fb, acc_old_fb, const_preds, folds, {}, args.seed),
        "new_band_no_fallback": summarize_variant(valid_df, preds_new_nofb, ones, const_preds, folds,
                                                  {k: {"band_hz": v["band_hz"]} for k, v in fold_bands.items()}, args.seed),
        "new_band_fb_smooth3": summarize_variant(valid_df, preds_new_fb, acc_new_fb, const_preds, folds, extra_new_fb, args.seed),
        "new_band_subharm_no_fallback": summarize_variant(valid_df, preds_sub_nofb, ones, const_preds, folds, extra_sub_nofb, args.seed),
        "new_band_subharm_fb_smooth3": summarize_variant(valid_df, preds_sub_fb, acc_sub_fb, const_preds, folds, extra_sub_fb, args.seed),
    }

    nulls = {
        "old_band_no_fallback": compute_exact_pearson_nulls(valid_df, old_bp, folds, 1000, args.seed),
        "new_band_no_fallback": compute_exact_pearson_nulls(valid_df, preds_new_nofb, folds, 1000, args.seed),
        "new_band_subharm_no_fallback": compute_exact_pearson_nulls(valid_df, preds_sub_nofb, folds, 1000, args.seed),
    }

    payload = {
        "fold_bands_p1_p99_margin20": fold_bands,
        "refs_outside_old_band_15_45": out_old_band,
        "subharmonic_audit_no_fallback": subharm_audit,
        "exact_pearson_nulls": nulls,
        "variants": variants,
    }
    save_json(payload, artifacts_dir(cfg) / "metrics" / "spectral_v3_band_subharm_logo_30s.json")

    print("=== 1. BANDES RETENUES PAR FOLD (p1-p99 train +/- 20 %) ===")
    for k, v in fold_bands.items():
        print(f"  test={k:14s} -> band_hz={v['band_hz']} | band_bpm={v['band_bpm']}")
    print("\n=== 1b. % REFERENCES HORS ANCIENNE BANDE [15, 45] resp/min ===")
    for k, v in out_old_band.items():
        print(f"  {k:14s}: {v}")
    print("\n=== 2. AUDIT SOUS-HARMONIQUE f -> f/2 (SANS repli) ===")
    print(" ", {k: v for k, v in subharm_audit.items() if k != "by_fold"})
    for bf in subharm_audit["by_fold"]:
        print("   ", bf)
    print("\n=== 3 & 4. COMPARAISON VARIANTES (6 FOLDS & 5 FOLDS HORS S013) ===")
    for name, v in variants.items():
        a6, a5 = v["all_6_folds"], v["indep_5_folds_excl_S013"]
        print(f"\n  [{name}]")
        print(f"    6 folds : beats={a6['beats_const_folds']}/6 | fold_MAE={a6['mean_std']['mae_bpm']['mean']:.2f}+/-{a6['mean_std']['mae_bpm']['std']:.2f} (med={a6['median']['mae_bpm']:.2f}) | fold_RMSE={a6['mean_std']['rmse_bpm']['mean']:.2f} | fold_r={a6['mean_std']['pearson']['mean']:.3f} (med={a6['median']['pearson']:.3f}) | pooled_MAE={a6['pooled']['mae_bpm']:.2f} | pooled_r={a6['pooled']['pearson']:.3f} (CI95 {a6['paired_bootstrap_95ci']['pearson_ci95']}) | dMAE={a6['paired_bootstrap_95ci']['delta_mae_point']:+.3f} CI95={a6['paired_bootstrap_95ci']['delta_mae_ci95']} (0_in={a6['paired_bootstrap_95ci']['delta_ci_contains_zero']}) | fb={a6['pooled']['fallback_rate']*100:.1f}%")
        print(f"    5 indep : beats={a5['beats_const_folds']}/5 | fold_MAE={a5['mean_std']['mae_bpm']['mean']:.2f}+/-{a5['mean_std']['mae_bpm']['std']:.2f} (med={a5['median']['mae_bpm']:.2f}) | fold_r={a5['mean_std']['pearson']['mean']:.3f} (med={a5['median']['pearson']:.3f}) | pooled_MAE={a5['pooled']['mae_bpm']:.2f} | pooled_r={a5['pooled']['pearson']:.3f} (CI95 {a5['paired_bootstrap_95ci']['pearson_ci95']}) | dMAE={a5['paired_bootstrap_95ci']['delta_mae_point']:+.3f} CI95={a5['paired_bootstrap_95ci']['delta_mae_ci95']} (0_in={a5['paired_bootstrap_95ci']['delta_ci_contains_zero']})")
    print("\n=== 5. NULLES EXACTES PEARSON (1000 permutations par video) ===")
    print(" ", nulls)


if __name__ == "__main__":
    main()
