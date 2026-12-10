"""Protocole de validation croisee Leave-One-Group-Out (LOGO) et agregation mean +/- std."""
from __future__ import annotations

import numpy as np
import pandas as pd


def make_logo_folds(df: pd.DataFrame, group_col: str = "subject_id",
                    ambiguous_groups: set[str] | None = None,
                    include_ambiguous: bool = False) -> list[dict]:
    """Genere les folds Leave-One-Group-Out.

    Chaque fold definit :
    - test_group : le groupe laisse en test (jamais utilise pour selectionner un checkpoint) ;
    - val_group  : un groupe interne au train (reserve a l'early stopping pour les modeles appris) ;
    - train_groups : les autres groupes.
    """
    ambiguous_groups = ambiguous_groups or set()
    groups = sorted(df[group_col].unique())
    if not include_ambiguous:
        groups = [g for g in groups if g not in ambiguous_groups]
    folds = []
    for i, test_g in enumerate(groups):
        others = [g for g in groups if g != test_g]
        val_g = others[i % len(others)] if len(others) >= 2 else None
        train_g = [g for g in others if g != val_g]
        folds.append({
            "fold": i + 1,
            "test_group": test_g,
            "test_group_ambiguous": test_g in ambiguous_groups,
            "internal_val_group": val_g,
            "train_groups": train_g,
        })
    return folds


def summarize_logo_metrics(fold_results: list[dict]) -> dict:
    """Agrege MAE, RMSE et Pearson en moyenne +/- ecart-type sur l'ensemble des folds."""
    out = {}
    for k in ("mae_bpm", "rmse_bpm", "pearson", "within_3bpm", "within_5bpm"):
        vals = [r[k] for r in fold_results if r.get(k) is not None and np.isfinite(r[k])]
        if vals:
            arr = np.asarray(vals, dtype=np.float64)
            out[k] = {"mean": float(arr.mean()), "std": float(arr.std(ddof=1) if arr.size > 1 else 0.0), "n_folds": int(arr.size)}
        else:
            out[k] = {"mean": None, "std": None, "n_folds": 0}
    return out
