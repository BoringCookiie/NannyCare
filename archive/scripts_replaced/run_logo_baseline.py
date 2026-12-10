"""Evalue la baseline non apprise (signal de mouvement thoracique video) en Leave-One-Group-Out.

N'entraine AUCUN reseau de neurones : sert de reference plancher sur les 21 283 fenetres
du manifeste deja produit par le pipeline (AIR_125 + AIR_400).
"""
import argparse

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd

from nannycare.config import artifacts_dir, load_config, load_contract, processed_dir, reports_dir, save_json
from nannycare.contract import spec_from_contract
from nannycare.evaluation.logo import make_logo_folds, summarize_logo_metrics
from nannycare.evaluation.metrics import rate_error_metrics
from nannycare.models.baseline_motion_resp import predict_recording_windows_baseline


def run_logo_baseline(cfg_path: str, methods=("fft_4s", "fft_12s", "peaks")) -> dict:
    cfg = load_config(cfg_path)
    contract = load_contract(cfg)
    spec = spec_from_contract(contract)
    pdir = processed_dir(cfg)
    df = pd.read_csv(pdir / "windows_manifest.csv")
    # Tous les groupes sont marques AMBIGU tant que l'identite n'est pas confirmee par les auteurs
    ambiguous = set(df["subject_id"].unique())
    folds = make_logo_folds(df, ambiguous_groups=ambiguous, include_ambiguous=True)

    # Calcul des predictions par enregistrement (1 seul chargement memmap par video)
    preds_by_method = {m: np.full(len(df), np.nan, dtype=np.float64) for m in methods}
    for cdir, g in df.groupby("cache_dir"):
        frames = np.load(pdir / cdir / "frames.npy", mmap_mode="r")
        idx = g.index.to_numpy()
        starts, ends = g["start_frame"].to_numpy(), g["end_frame"].to_numpy()
        for m in methods:
            preds_by_method[m][idx] = predict_recording_windows_baseline(
                frames, spec.target_fps, starts, ends, bpm_range=spec.rate_range, method=m)

    results = {}
    for m in methods:
        pred_all = preds_by_method[m]
        fold_rows = []
        for f in folds:
            mask = (df["subject_id"] == f["test_group"]).to_numpy()
            ref = df.loc[mask, "resp_rate_bpm"].to_numpy()
            valid = (df.loc[mask, "resp_rate_valid"].to_numpy() > 0.5) & np.isfinite(pred_all[mask])
            met = rate_error_metrics(pred_all[mask], ref, valid)
            fold_rows.append({"fold": f["fold"], "test_group": f["test_group"],
                              "ambiguous": f["test_group_ambiguous"],
                              "n_windows": int(mask.sum()), **met})
        results[m] = {"folds": fold_rows, "summary": summarize_logo_metrics(fold_rows)}

    payload = {
        "dataset": cfg["dataset"]["name"],
        "protocol": "Leave-One-Group-Out (6 groupes provisoires, TOUS marques AMBIGU)",
        "windowing": {"window_sec": spec.window_sec, "stride_sec": spec.stride_sec, "target_fps": spec.target_fps},
        "reference_source": "HDF5 respiration -> peaks_ibi (derive exclusivement du HDF5)",
        "methods": results,
    }
    save_json(payload, artifacts_dir(cfg) / "metrics" / "logo_baseline_metrics.json")

    lines = [
        "# Baseline non apprise — Validation croisée Leave-One-Group-Out (`AIR_125 + AIR_400`)", "",
        "> **Réserve sur les groupes** : les 6 groupes ci-dessous sont marqués **`AMBIGU`** (identité nourrisson non prouvée sans confirmation des auteurs ; voir [`docs/sujets_et_perimetre.md`](../docs/sujets_et_perimetre.md)).",
        f"> **Fenêtrage** : `{spec.window_sec} s`, pas `{spec.stride_sec} s`, `{spec.target_fps} Hz` (contrat v{spec.version}). **Référence** : `peaks_ibi` dérivée exclusivement du signal `respiration` HDF5.", "",
    ]
    for m, res in results.items():
        s = res["summary"]
        fmt = lambda d: "n/a" if d["mean"] is None else f"{d['mean']:.2f} ± {d['std']:.2f}"
        lines += [
            f"## Méthode `{m}` (zone thoracique centrale 50 %)",
            f"- **Moyenne ± écart-type (6 folds)** : MAE = **{fmt(s['mae_bpm'])}** resp/min | RMSE = **{fmt(s['rmse_bpm'])}** resp/min | Pearson = **{fmt(s['pearson'])}**", "",
            "| Fold | Groupe test (`AMBIGU`) | Fenêtres valides | MAE (resp/min) | RMSE (resp/min) | Pearson |",
            "|---:|---|---:|---:|---:|---:|",
        ]
        for r in res["folds"]:
            f1 = lambda v: "n/a" if v is None else f"{v:.3f}"
            lines.append(f"| {r['fold']} | `{r['test_group']}` | {r['n_valid']} / {r['n_windows']} | {f1(r['mae_bpm'])} | {f1(r['rmse_bpm'])} | {f1(r['pearson'])} |")
        lines.append("")
    (reports_dir(cfg) / "logo_baseline_report.md").write_text("\n".join(lines), encoding="utf-8")
    return payload


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/air400_real.yaml")
    out = run_logo_baseline(ap.parse_args().config)
    for m, res in out["methods"].items():
        print(m, res["summary"])
