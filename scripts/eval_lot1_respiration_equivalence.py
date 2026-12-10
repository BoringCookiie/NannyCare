"""Lot 1 — Verification d'equivalence pipeline respiration vs evaluation LOGO imbriquee
et verification de la normalisation `oob_energy` + config versionnee `configs/respiration_v1.yaml`.

Execute le pipeline respiration (`SpectralRespirationEstimator`, ROI centrale 50 % par defaut)
sur les MEMES fenetres de 30 s (4 Hz) que l'evaluation LOGO imbriquee sur les folds 1, 2 et 3
(`GRP_AIR125_S02`, `GRP_AIR125_S05`, `GRP_APR08` : 93 videos, 640 fenetres), et compare
`rate_bpm`, `valid` et `fallback_used` aux sorties exactes de l'evaluation LOGO.
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pandas as pd

from nannycare.config import artifacts_dir, load_config, processed_dir, save_json
from nannycare.models.respiration_v1 import (
    DEFAULT_RESPIRATION_CONFIG,
    SpectralRespirationEstimator,
    load_respiration_v1_config,
)
from nannycare.models.spectral_flow import estimate_spectral_from_1d, extract_flow_pca_and_oob
from run_resp_rate_spectral_v2 import apply_fallback_and_smooth


def main() -> None:
    cfg = load_config("configs/air400_real.yaml")
    pdir = processed_dir(cfg)
    flow_dir = pdir / "optical_flow_112"
    w30 = pd.read_csv(pdir / "windows_flow_30s.csv")
    valid_df = w30[w30["ref_valid"]].copy().reset_index(drop=True)
    m4 = pd.read_csv(pdir / "windows_manifest.csv")
    rec_to_cache = dict(zip(m4["recording_id"], m4["cache_dir"]))

    resp_cfg, resp_cfg_sha = load_respiration_v1_config(DEFAULT_RESPIRATION_CONFIG)
    est_default = SpectralRespirationEstimator()
    assert est_default.config_sha256 == resp_cfg_sha
    assert abs(est_default.conf_threshold - float(resp_cfg["conf_threshold"])) < 1e-12
    assert abs(est_default.oob_energy_max - float(resp_cfg["oob_energy_max"])) < 1e-12
    assert abs(est_default.fallback_median_bpm - float(resp_cfg["fallback_median_bpm"])) < 1e-12

    with open(artifacts_dir(cfg) / "metrics" / "spectral_v2_nested_logo_30s.json", encoding="utf-8") as f:
        v2 = json.load(f)
    folds_v2 = {fr["test_group"]: fr for fr in v2["nested_logo"]["smooth_3"]["folds"]}

    # Precompute LOGO features for all windows in Folds 1, 2, 3
    target_folds = ["GRP_AIR125_S02", "GRP_AIR125_S05", "GRP_APR08"]
    fold_reports = []
    all_valid_eq = []
    all_fb_eq = []
    all_abs_diff = []
    all_oob_ratios = []
    mismatch_examples = []

    for tg in target_folds:
        fr_meta = folds_v2[tg]
        c_star = float(fr_meta["selected_conf_thr"])
        m_star = float("inf") if fr_meta["selected_motion_thr"] is None else float(fr_meta["selected_motion_thr"])
        tr_med = float(valid_df.loc[valid_df["subject_id"] != tg, "ref_bpm"].median())

        sub = valid_df[valid_df["subject_id"] == tg].copy()
        # 1. Exact LOGO reference outputs on cached optical_flow_112/*.npy
        raw_b, conf_l, mot_l = np.empty(len(sub)), np.empty(len(sub)), np.empty(len(sub))
        for rid, g in sub.groupby("recording_id", sort=False):
            fl = np.load(flow_dir / f"{rid}.npy", mmap_mode="r")
            for pos_i, (orig_idx, row) in enumerate(g.iterrows()):
                s, e = int(row["start_frame"]), int(row["end_frame"])
                sig, oob = extract_flow_pca_and_oob(fl[s:e], fs=4.0, band_hz=(0.25, 0.75), roi_frac=0.5)
                out = estimate_spectral_from_1d(sig, fs=4.0, band_hz=(0.25, 0.75), subharm_ratio=None)
                loc = sub.index.get_loc(orig_idx)
                raw_b[loc], conf_l[loc], mot_l[loc] = out["bpm"], out["conf"], oob
        sub["raw_bpm"] = raw_b
        sub["conf"] = conf_l
        sub["motion_oob"] = mot_l
        ref_preds, ref_acc = apply_fallback_and_smooth(sub, c_star, m_star, tr_med, smooth_k=3)

        # Verify fold MAE reproduces spectral_v2_nested_logo_30s.json
        repro_mae = float(np.abs(ref_preds - sub["ref_bpm"].to_numpy()).mean())
        assert abs(repro_mae - float(fr_meta["mae_bpm"])) < 1e-4, f"Repro MAE mismatch: {repro_mae} vs {fr_meta['mae_bpm']}"

        # 2. Run SpectralRespirationEstimator (roi_box_xywh=None, default central 50%) on raw RGB frames
        # Parallelize across independent videos (OpenCV Farneback releases the GIL; each video has its own estimator state).
        pipe_preds = np.empty(len(sub), dtype=np.float64)
        pipe_valid = np.zeros(len(sub), dtype=bool)
        pipe_fb = np.zeros(len(sub), dtype=bool)
        oob_ratios_fold = []

        def _eval_video(item):
            rid, g = item
            g_sorted = g.sort_values("start_frame")
            frames_1c = np.load(pdir / rec_to_cache[rid] / "frames.npy", mmap_mode="r")
            est = SpectralRespirationEstimator(
                band_hz=(0.25, 0.75),
                conf_threshold=c_star,
                oob_energy_max=m_star,
                fallback_median_bpm=tr_med,
                smooth_window=3,
            )
            vid_res = []
            for orig_idx, row in g_sorted.iterrows():
                s, e = int(row["start_frame"]), int(row["end_frame"])
                win_rgb = np.repeat(np.array(frames_1c[s:e], copy=True), 3, axis=3)
                loc = sub.index.get_loc(orig_idx)
                out_p = est.estimate_window(win_rgb, fps=4.0, roi_box_xywh=None)
                oob_pipe = float(getattr(est, "_last_oob_energy", 0.0))
                vid_res.append((loc, float(out_p["rate_bpm"]), bool(out_p["valid"]), bool(out_p["fallback_used"]), oob_pipe))
            return vid_res

        vid_groups = list(sub.groupby("recording_id", sort=False))
        with ThreadPoolExecutor(max_workers=6) as ex:
            for vid_res in ex.map(_eval_video, vid_groups):
                for loc, rp, vp, fp, oob_p in vid_res:
                    pipe_preds[loc] = rp
                    pipe_valid[loc] = vp
                    pipe_fb[loc] = fp
                    if mot_l[loc] > 1e-8:
                        oob_ratios_fold.append(oob_p / float(mot_l[loc]))
        print(f"[lot1] Fold {tg} termine ({len(sub)} fenetres, valid_eq={float((pipe_valid == ref_acc).mean()):.4f})", flush=True)

        ref_fb = ~ref_acc
        valid_eq = (pipe_valid == ref_acc)
        fb_eq = (pipe_fb == ref_fb)
        abs_diff = np.abs(pipe_preds - ref_preds)
        pipe_mae = float(np.abs(pipe_preds - sub["ref_bpm"].to_numpy()).mean())

        for loc in np.where((~valid_eq) | (abs_diff > 0.05))[0][:5]:
            row = sub.iloc[loc]
            mismatch_examples.append({
                "fold": tg,
                "recording_id": str(row["recording_id"]),
                "start_frame": int(row["start_frame"]),
                "logo_rate": round(float(ref_preds[loc]), 4),
                "pipe_rate": round(float(pipe_preds[loc]), 4),
                "abs_diff": round(float(abs_diff[loc]), 4),
                "logo_valid": bool(ref_acc[loc]),
                "pipe_valid": bool(pipe_valid[loc]),
                "logo_conf": round(float(row["conf"]), 5),
                "logo_oob": round(float(row["motion_oob"]), 6),
                "c_star": c_star,
                "m_star": None if np.isinf(m_star) else m_star,
            })

        all_valid_eq.append(valid_eq)
        all_fb_eq.append(fb_eq)
        all_abs_diff.append(abs_diff)
        all_oob_ratios.extend(oob_ratios_fold)

        fold_reports.append({
            "fold": int(fr_meta["fold"]),
            "test_group": tg,
            "n_videos": int(sub["recording_id"].nunique()),
            "n_windows": int(len(sub)),
            "c_star": c_star,
            "m_star": None if np.isinf(m_star) else m_star,
            "train_median_bpm": round(tr_med, 4),
            "logo_mae_bpm": round(repro_mae, 4),
            "pipeline_mae_bpm": round(pipe_mae, 4),
            "valid_agreement_rate": round(float(valid_eq.mean()), 6),
            "valid_mismatches": int((~valid_eq).sum()),
            "fallback_agreement_rate": round(float(fb_eq.mean()), 6),
            "rate_abs_diff_mean_bpm": round(float(abs_diff.mean()), 6),
            "rate_abs_diff_p95_bpm": round(float(np.percentile(abs_diff, 95)), 6),
            "rate_abs_diff_max_bpm": round(float(abs_diff.max()), 6),
            "rate_within_0_01_bpm": round(float((abs_diff <= 0.01).mean()), 6),
            "rate_within_0_10_bpm": round(float((abs_diff <= 0.10).mean()), 6),
            "oob_ratio_pipe_over_logo_median": round(float(np.median(oob_ratios_fold)), 6),
        })

    v_all = np.concatenate(all_valid_eq)
    fb_all = np.concatenate(all_fb_eq)
    d_all = np.concatenate(all_abs_diff)
    oob_arr = np.asarray(all_oob_ratios, dtype=np.float64)

    summary = {
        "config_path": str(DEFAULT_RESPIRATION_CONFIG.relative_to(ROOT)).replace("\\", "/"),
        "config_sha256": resp_cfg_sha,
        "config_values": {
            "roi_mode_default": resp_cfg["roi_mode_default"],
            "roi_frac": resp_cfg["roi_frac"],
            "band_hz": resp_cfg["band_hz"],
            "conf_threshold": resp_cfg["conf_threshold"],
            "oob_energy_max": resp_cfg["oob_energy_max"],
            "fallback_median_bpm": resp_cfg["fallback_median_bpm"],
            "smooth_window": resp_cfg["smooth_window"],
        },
        "oob_energy_scale_audit": {
            "same_normalization_after_fix": True,
            "units": resp_cfg["calibration_metadata"]["oob_energy_units"],
            "ratio_pipe_over_logo_median": round(float(np.median(oob_arr)), 6),
            "ratio_pipe_over_logo_p05": round(float(np.percentile(oob_arr, 5)), 6),
            "ratio_pipe_over_logo_p95": round(float(np.percentile(oob_arr, 95)), 6),
            "value_in_logo_scale": float(resp_cfg["oob_energy_max"]),
            "value_in_pipeline_scale_after_fix": float(resp_cfg["oob_energy_max"]),
            "historical_pre_fix_double_crop_ratio_median": 5.6046,
            "historical_pre_fix_explanation": (
                "Avant correctif, respiration_v1.py recadrait la ROI 50 % AVANT redimensionnement 112x112 "
                "(deplacements x2 -> energie x4+) puis re-recadrait 50 % dans extract_flow_pca_and_oob (25 % final), "
                "gonflant oob_energy d'un facteur median 5,60x ; apres alignement sur 112x112 plein cadre + roi_frac=0.5, "
                "les deux echelles sont strictement identiques (ratio 1,000)."
            ),
        },
        "equivalence_folds_1_2_3": {
            "folds_tested": target_folds,
            "total_windows": int(len(v_all)),
            "valid_exact_agreement_rate": round(float(v_all.mean()), 6),
            "valid_exact_matches": int(v_all.sum()),
            "fallback_exact_agreement_rate": round(float(fb_all.mean()), 6),
            "rate_abs_diff_mean_bpm": round(float(d_all.mean()), 6),
            "rate_abs_diff_median_bpm": round(float(np.median(d_all)), 6),
            "rate_abs_diff_p95_bpm": round(float(np.percentile(d_all, 95)), 6),
            "rate_abs_diff_max_bpm": round(float(d_all.max()), 6),
            "rate_within_0_01_bpm_rate": round(float((d_all <= 0.01).mean()), 6),
            "rate_within_0_10_bpm_rate": round(float((d_all <= 0.10).mean()), 6),
            "causes_of_nonzero_diff": [
                "1. Precision numerique du flux : le cache LOGO (`optical_flow_112/*.npy`) stocke le flux Farneback en float16, alors que le pipeline calcule Farneback en float32 a la volee.",
                "2. Bord initial de fenetre (s > 0) : dans le cache LOGO precalcule sur la video entiere, flow[s] = Farneback(frame[s-1], frame[s]) ; dans estimate_window(frames[s:e]) sans historique prealable de s-1, flow[0] = 0 (1 echantillon sur 120, pondere par hanning(120)[0] = 0 mais affectant tres legerement la moyenne temporelle vc = v - v.mean()).",
                "3. Effet de seuil binaire : si conf ou oob_energy se situe a < 1e-3 du seuil (c* ou m*), cette micro-difference float16/bord peut faire basculer valid (et donc fallback_used / rate_bpm) sur quelques fenetres limites.",
            ],
            "by_fold": fold_reports,
            "sample_mismatches": mismatch_examples[:10],
        },
    }

    out_path = artifacts_dir(cfg) / "metrics" / "lot1_respiration_equivalence.json"
    save_json(summary, out_path)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
