"""Etape 5 - Partitions train/val/test STRICTEMENT par nourrisson."""
from __future__ import annotations

import pandas as pd

from ..config import processed_dir, save_json
from ..data.windowing import split_subjects
from .common import PipelineError, save_report


def assign_splits(df: pd.DataFrame, subject_split: dict) -> pd.DataFrame:
    out = df.copy()
    out["split"] = out["subject_id"].map(subject_split)
    return out


def run_splits(cfg: dict, contract: dict, reports: dict) -> dict:
    lay = cfg["dataset"]["layout"]
    if lay.get("require_validated_subject_mapping", False) and not lay.get("subject_mapping_validated", False):
        raise PipelineError(
            "Split train/val/test bloque : le mapping des sujets (subject_alias_map) n'est pas valide "
            "(risque de fuite multi-sessions : AIR400_S05..S10 = S013_1..6, AIR400_S03/S04 = S09_1/S09_2, "
            "dates nooie communes avec AIR_125). Renseigner subject_alias_map et passer "
            "subject_mapping_validated: true apres validation equipe.")
    pdir = processed_dir(cfg)
    df = pd.read_csv(pdir / "windows_manifest.csv")
    subject_split = split_subjects(df["subject_id"].unique(), cfg["splits"], int(cfg["seed"]))
    dfs = assign_splits(df, subject_split)
    sets = {k: sorted(s for s, v in subject_split.items() if v == k) for k in ("train", "val", "test")}
    if (set(sets["train"]) & set(sets["val"])) or (set(sets["train"]) & set(sets["test"])) \
            or (set(sets["val"]) & set(sets["test"])):
        raise PipelineError("fuite de sujets entre partitions")
    dfs.to_csv(pdir / "windows_with_splits.csv", index=False)
    save_json({"seed": int(cfg["seed"]), "subjects": sets}, pdir / "splits.json")
    stats = {}
    for k in sets:
        d = dfs[dfs["split"] == k]
        stats[k] = {"n_subjects": len(sets[k]), "n_windows": int(len(d)),
                    "positive_window_fraction": float(d["motion_label"].mean()) if len(d) else None}
    report = {"step": "splits", "seed": int(cfg["seed"]), "subjects": sets, "stats": stats,
              "split_unit": "subject_id"}
    save_report(cfg, "splits", report)
    return report
