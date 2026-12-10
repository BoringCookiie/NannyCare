"""Verifications de validite v1 (A1: nulle, A2: lag sans fuite, A5: seuil sur val -> test).

AUCUN nouvel entrainement. Lit les donnees deja pretraitees et le checkpoint existant.
"""
import argparse

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from nannycare.config import artifacts_dir, load_config, load_contract, processed_dir, save_json
from nannycare.contract import spec_from_contract
from nannycare.data.dataset import WindowedAIR400Dataset
from nannycare.evaluation.logo import make_logo_folds
from nannycare.models.baseline_motion_resp import extract_thoracic_motion_signal
from nannycare.models.mobilenet_gru import MobileNetV3GRU
from nannycare.signal_utils import bandpass


def xcorr_at_lag(a: np.ndarray, b: np.ndarray, k: int) -> float:
    a = (a - a.mean()) / (a.std() + 1e-8)
    b = (b - b.mean()) / (b.std() + 1e-8)
    if k >= 0:
        x, y = a[:len(a) - k], b[k:]
    else:
        x, y = a[-k:], b[:len(b) + k]
    return float(np.dot(x, y) / max(len(x), 1))


def max_abs_xcorr(a: np.ndarray, b: np.ndarray, fs: float, max_lag_sec: float = 3.0):
    a = (a - a.mean()) / (a.std() + 1e-8)
    b = (b - b.mean()) / (b.std() + 1e-8)
    max_k = int(round(max_lag_sec * fs))
    best_r, best_k = 0.0, 0
    for k in range(-max_k, max_k + 1):
        if k >= 0:
            x, y = a[:len(a) - k], b[k:]
        else:
            x, y = a[-k:], b[:len(b) + k]
        c = float(np.dot(x, y) / max(len(x), 1))
        if abs(c) > abs(best_r):
            best_r, best_k = c, k
    return best_k / fs, best_r


def phase_randomized_surrogate(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Signal de meme spectre de puissance que x, a phases uniformement aleatoires."""
    x = np.asarray(x, dtype=np.float64)
    F = np.fft.rfft(x - x.mean())
    phases = rng.uniform(0.0, 2.0 * np.pi, size=len(F))
    phases[0] = 0.0
    if len(x) % 2 == 0:
        phases[-1] = 0.0
    F_surr = np.abs(F) * np.exp(1j * phases)
    return np.fft.irfft(F_surr, n=len(x))


def extract_raw_roi50(frames: np.ndarray) -> np.ndarray:
    x = frames[..., 0].astype(np.float64) if frames.ndim == 4 else frames.astype(np.float64)
    _, h, w = x.shape
    r0, r1 = int(h * 0.25), int(h * 0.75)
    c0, c1 = int(w * 0.25), int(w * 0.75)
    return x[:, r0:r1, c0:c1].mean(axis=(1, 2))


def summarize_abs(arr) -> dict:
    a = np.asarray(arr, dtype=np.float64)
    return {
        "n": int(len(a)),
        "q25": round(float(np.percentile(a, 25)), 3),
        "median": round(float(np.median(a)), 3),
        "q75": round(float(np.percentile(a, 75)), 3),
        "p95": round(float(np.percentile(a, 95)), 3),
        "pct_gt_03": round(float((a > 0.3).mean() * 100), 1),
        "pct_gt_05": round(float((a > 0.5).mean() * 100), 1),
    }


def eval_pause_threshold(y_active: np.ndarray, p_active: np.ndarray, thr_pause: float,
                         stride_sec: float, abst_band: tuple[float, float] | None = None) -> dict:
    """Evalue la detection de pause respiratoire (evenement d'alerte : y_pause = 1 - y_active).

    Alerte si p_pause = (1 - p_active) >= thr_pause.
    Si abst_band=(lo, hi) est fourni, les fenetres avec p_pause dans [lo, hi) sont en abstention.
    """
    y_pause = (y_active < 0.5).astype(int)
    p_pause = 1.0 - p_active
    n_tot = len(y_pause)
    hours = (n_tot * stride_sec) / 3600.0
    if abst_band is not None:
        lo, hi = abst_band
        abstain = (p_pause >= lo) & (p_pause < hi)
        decided = ~abstain
        y_pred = (p_pause >= hi).astype(int)
    else:
        abstain = np.zeros(n_tot, dtype=bool)
        decided = np.ones(n_tot, dtype=bool)
        y_pred = (p_pause >= thr_pause).astype(int)

    tp = int(((y_pause == 1) & (y_pred == 1) & decided).sum())
    fp = int(((y_pause == 0) & (y_pred == 1) & decided).sum())
    fn = int(((y_pause == 1) & (y_pred == 0) & decided).sum())
    tn = int(((y_pause == 0) & (y_pred == 0) & decided).sum())
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec_decided = tp / (tp + fn) if (tp + fn) else 0.0
    n_pos_tot = int(y_pause.sum())
    rec_all = tp / n_pos_tot if n_pos_tot else 0.0
    fp_per_hour = fp / hours if hours > 0 else 0.0
    abst_rate = float(abstain.mean())
    f1 = 2 * prec * rec_all / (prec + rec_all) if (prec + rec_all) else 0.0
    return {
        "thr_pause": round(float(thr_pause), 4),
        "abst_band": [round(float(abst_band[0]), 4), round(float(abst_band[1]), 4)] if abst_band else None,
        "precision": round(prec, 4),
        "recall": round(rec_all, 4),
        "recall_on_decided": round(rec_decided, 4),
        "f1_pause": round(f1, 4),
        "fp_per_hour": round(fp_per_hour, 2),
        "abstention_rate": round(abst_rate, 4),
        "confusion_decided": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "n_abstained": int(abstain.sum()),
        "n_pause_total": n_pos_tot,
        "n_windows": n_tot,
        "duration_hours": round(hours, 3),
    }


@torch.no_grad()
def predict_activity_probs(cfg, contract, split: str, model, device):
    ds = WindowedAIR400Dataset(cfg, contract, split)
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)
    ys, ps = [], []
    for x, tgt, _ in loader:
        out = model(x.to(device))
        ps.append(torch.sigmoid(out["resp_activity_logit"]).cpu().numpy())
        ys.append(tgt["resp_activity"].numpy())
    return np.concatenate(ys), np.concatenate(ps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/air400_real.yaml")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    cfg = load_config(args.config)
    contract = load_contract(cfg)
    spec = spec_from_contract(contract)
    pdir = processed_dir(cfg)
    df = pd.read_csv(pdir / "windows_manifest.csv")
    rng = np.random.default_rng(args.seed)
    band = (spec.rate_range[0] / 60.0, min(spec.rate_range[1] / 60.0, 0.45 * spec.target_fps))

    # --- A1 & A2: 374 pairs ---
    rows = []
    null_circ = {s: {"diff": [], "raw": []} for s in (10, 20, 30)}
    null_phase = {"diff": [], "raw": []}

    for cdir, g in df.groupby("cache_dir"):
        rid = g["recording_id"].iloc[0]
        sid = g["subject_id"].iloc[0]
        frames = np.load(pdir / cdir / "frames.npy", mmap_mode="r")
        resp_ref = np.load(pdir / cdir / "meta.npz")["resp_aligned"].astype(np.float64)

        s_diff = bandpass(extract_thoracic_motion_signal(frames, 0.5), spec.target_fps, band)
        s_raw = bandpass(extract_raw_roi50(frames), spec.target_fps, band)

        lag_d, r_d = max_abs_xcorr(resp_ref, s_diff, spec.target_fps, 3.0)
        lag_r, r_r = max_abs_xcorr(resp_ref, s_raw, spec.target_fps, 3.0)
        r0_d = xcorr_at_lag(resp_ref, s_diff, 0)
        r0_r = xcorr_at_lag(resp_ref, s_raw, 0)
        rows.append({
            "recording_id": rid, "subject_id": sid,
            "diff_lag_opt": lag_d, "diff_abs_r_opt": abs(r_d), "diff_r_lag0": r0_d, "diff_abs_r_lag0": abs(r0_d),
            "raw_lag_opt": lag_r, "raw_abs_r_opt": abs(r_r), "raw_r_lag0": r0_r, "raw_abs_r_lag0": abs(r0_r),
            "resp_ref": resp_ref, "s_diff": s_diff, "s_raw": s_raw,
        })

        # Circular shift nulls: 10 s, 20 s, 30 s
        for shift_s in (10, 20, 30):
            k_roll = int(round(shift_s * spec.target_fps))
            ref_shift = np.roll(resp_ref, k_roll)
            _, rn_d = max_abs_xcorr(ref_shift, s_diff, spec.target_fps, 3.0)
            _, rn_r = max_abs_xcorr(ref_shift, s_raw, spec.target_fps, 3.0)
            null_circ[shift_s]["diff"].append(abs(rn_d))
            null_circ[shift_s]["raw"].append(abs(rn_r))

        # Phase-randomized surrogates (5 draws per video = 1870 null draws)
        for _ in range(5):
            ref_ph = phase_randomized_surrogate(resp_ref, rng)
            _, rn_d = max_abs_xcorr(ref_ph, s_diff, spec.target_fps, 3.0)
            _, rn_r = max_abs_xcorr(ref_ph, s_raw, spec.target_fps, 3.0)
            null_phase["diff"].append(abs(rn_d))
            null_phase["raw"].append(abs(rn_r))

    a1 = {
        "real_biased_max_lag": {
            "diff": summarize_abs([r["diff_abs_r_opt"] for r in rows]),
            "raw": summarize_abs([r["raw_abs_r_opt"] for r in rows]),
        },
        "null_circular_shift": {
            str(s): {"diff": summarize_abs(null_circ[s]["diff"]), "raw": summarize_abs(null_circ[s]["raw"])}
            for s in (10, 20, 30)
        },
        "null_circular_pooled": {
            "diff": summarize_abs(null_circ[10]["diff"] + null_circ[20]["diff"] + null_circ[30]["diff"]),
            "raw": summarize_abs(null_circ[10]["raw"] + null_circ[20]["raw"] + null_circ[30]["raw"]),
        },
        "null_phase_randomized": {
            "diff": summarize_abs(null_phase["diff"]),
            "raw": summarize_abs(null_phase["raw"]),
        },
    }

    # --- A2: Unbiased lag=0 and LOGO train-estimated lag applied to test ---
    pdf = pd.DataFrame([{k: v for k, v in r.items() if k not in ("resp_ref", "s_diff", "s_raw")} for r in rows])
    folds = make_logo_folds(pdf, ambiguous_groups=set(pdf["subject_id"].unique()), include_ambiguous=True)
    logo_lag_rows = {"diff": [], "raw": []}
    for f in folds:
        tg = f["test_group"]
        train_rows = [r for r in rows if r["subject_id"] != tg]
        test_rows = [r for r in rows if r["subject_id"] == tg]
        for sig_name in ("diff", "raw"):
            # Estimate single lag on train ONLY (median lag of train recordings)
            tr_lags = [r[f"{sig_name}_lag_opt"] for r in train_rows]
            lag_tr = float(np.median(tr_lags))
            k_tr = int(round(lag_tr * spec.target_fps))
            test_r_tr = [abs(xcorr_at_lag(r["resp_ref"], r[f"s_{sig_name}"], k_tr)) for r in test_rows]
            test_r_0 = [r[f"{sig_name}_abs_r_lag0"] for r in test_rows]
            logo_lag_rows[sig_name].append({
                "fold": f["fold"], "test_group": tg, "n_videos": len(test_rows),
                "train_median_lag_sec": lag_tr,
                "test_abs_r_at_train_lag_median": round(float(np.median(test_r_tr)), 3),
                "test_abs_r_at_lag0_median": round(float(np.median(test_r_0)), 3),
            })

    # Pooled unbiased test |r| using train-estimated lag per fold
    pooled_train_lag = {"diff": [], "raw": []}
    for f in folds:
        tg = f["test_group"]
        train_rows = [r for r in rows if r["subject_id"] != tg]
        test_rows = [r for r in rows if r["subject_id"] == tg]
        for sig_name in ("diff", "raw"):
            k_tr = int(round(float(np.median([r[f"{sig_name}_lag_opt"] for r in train_rows])) * spec.target_fps))
            pooled_train_lag[sig_name].extend(abs(xcorr_at_lag(r["resp_ref"], r[f"s_{sig_name}"], k_tr)) for r in test_rows)

    a2 = {
        "lag0_all_374": {
            "diff": summarize_abs([r["diff_abs_r_lag0"] for r in rows]),
            "raw": summarize_abs([r["raw_abs_r_lag0"] for r in rows]),
        },
        "train_estimated_lag_logo_pooled": {
            "diff": summarize_abs(pooled_train_lag["diff"]),
            "raw": summarize_abs(pooled_train_lag["raw"]),
        },
        "logo_per_fold": logo_lag_rows,
    }

    # --- A5: Calibrate decision threshold on VALIDATION ONLY, freeze, evaluate TEST ONCE ---
    ckpt_path = artifacts_dir(cfg) / "checkpoints" / "mobilenet_v3_gru_best.pt"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model = MobileNetV3GRU(**ckpt["model_kwargs"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    y_val, p_val = predict_activity_probs(cfg, contract, "val", model, device)
    y_test, p_test = predict_activity_probs(cfg, contract, "test", model, device)

    p_pause_val = 1.0 - p_val
    # Candidate thresholds strictly on VALIDATION (quantiles + standard 0.5)
    grid = np.unique(np.concatenate([
        np.linspace(0.005, 0.95, 190),
        np.quantile(p_pause_val, np.linspace(0.50, 0.995, 50)),
    ]))

    # Criterion 1: maximize F1_pause on validation
    val_grid = [eval_pause_threshold(y_val, p_val, float(t), spec.stride_sec) for t in grid]
    best_f1_val = max(val_grid, key=lambda d: (d["f1_pause"], -d["fp_per_hour"]))

    # Criterion 2: low-FP operating point on validation (FP/h <= 30, maximize recall)
    low_fp_cands = [d for d in val_grid if d["fp_per_hour"] <= 30.0]
    best_lowfp_val = max(low_fp_cands, key=lambda d: (d["recall"], -d["fp_per_hour"])) if low_fp_cands else best_f1_val

    # Criterion 3: abstention zone around val F1 threshold [0.5*t, 1.5*t] clipped to [0,1] (frozen from val)
    t_star = best_f1_val["thr_pause"]
    q_lo = float(np.clip(t_star * 0.75, 0.0, 0.99))
    q_hi = float(np.clip(t_star * 1.25, q_lo + 1e-4, 1.0))

    # Freeze thresholds from VAL and evaluate TEST ONCE
    a5 = {
        "module_status": "NON VALIDE — ne doit pas declencher d'alerte seul",
        "calibration_split": "val (GRP_S013_JUN, 10255 fenetres)",
        "evaluation_split": "test (GRP_JAN16, 2337 fenetres)",
        "val_p_pause_summary": {
            "n_pause": int((y_val < 0.5).sum()), "n_active": int((y_val >= 0.5).sum()),
            "min": round(float(p_pause_val.min()), 4), "median": round(float(np.median(p_pause_val)), 4),
            "p95": round(float(np.percentile(p_pause_val, 95)), 4), "max": round(float(p_pause_val.max()), 4),
        },
        "operating_points_frozen_from_val": [
            {
                "name": "Seuil defaut (0.50, non calibre)",
                "val": eval_pause_threshold(y_val, p_val, 0.50, spec.stride_sec),
                "test_once": eval_pause_threshold(y_test, p_test, 0.50, spec.stride_sec),
            },
            {
                "name": "Calibre val (max F1 pause)",
                "val": best_f1_val,
                "test_once": eval_pause_threshold(y_test, p_test, best_f1_val["thr_pause"], spec.stride_sec),
            },
            {
                "name": "Calibre val (FP/h <= 30)",
                "val": best_lowfp_val,
                "test_once": eval_pause_threshold(y_test, p_test, best_lowfp_val["thr_pause"], spec.stride_sec),
            },
            {
                "name": "Calibre val + bande d'abstention (+/-25 % autour de t*)",
                "val": eval_pause_threshold(y_val, p_val, t_star, spec.stride_sec, (q_lo, q_hi)),
                "test_once": eval_pause_threshold(y_test, p_test, t_star, spec.stride_sec, (q_lo, q_hi)),
            },
        ],
    }

    out = {"A1_null_reference": a1, "A2_unbiased_lag": a2, "A5_decision_threshold": a5}
    save_json(out, artifacts_dir(cfg) / "metrics" / "v1_validity_checks.json")

    print("=== A1: REAL (BIASED MAX LAG) vs NULL DISTRIBUTIONS ===")
    print("  Real diff:", a1["real_biased_max_lag"]["diff"])
    print("  Null circ pooled diff:", a1["null_circular_pooled"]["diff"])
    print("  Null phase rand diff: ", a1["null_phase_randomized"]["diff"])
    print("  Real raw: ", a1["real_biased_max_lag"]["raw"])
    print("  Null circ pooled raw: ", a1["null_circular_pooled"]["raw"])
    print("  Null phase rand raw:  ", a1["null_phase_randomized"]["raw"])
    print("\n=== A2: UNBIASED LAG=0 & TRAIN-ESTIMATED LAG ===")
    print("  Lag=0 diff:", a2["lag0_all_374"]["diff"])
    print("  Lag=0 raw: ", a2["lag0_all_374"]["raw"])
    print("  LOGO train-lag diff:", a2["train_estimated_lag_logo_pooled"]["diff"])
    print("  LOGO train-lag raw: ", a2["train_estimated_lag_logo_pooled"]["raw"])
    print("\n=== A5: DECISION THRESHOLD (CALIBRATED ON VAL, EVALUATED ONCE ON TEST) ===")
    print("  val p_pause:", a5["val_p_pause_summary"])
    for op in a5["operating_points_frozen_from_val"]:
        print(f"  [{op['name']}]")
        print("    VAL :", op["val"])
        print("    TEST:", op["test_once"])


if __name__ == "__main__":
    main()
