"""Etape 7 - Controles qualite automatises (fuite, alignement, bornes, masques, contrat)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import processed_dir
from ..contract import spec_from_contract
from .common import save_report


def check_no_leakage(df: pd.DataFrame, subjects: dict) -> list[str]:
    errs = []
    sets = {k: set(v) for k, v in subjects.items()}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        if sets[a] & sets[b]:
            errs.append(f"sujets communs {a}/{b}: {sorted(sets[a] & sets[b])}")
    per = df.groupby("subject_id")["split"].nunique()
    for s in per[per > 1].index:
        errs.append(f"fenetres du sujet {s} dans plusieurs splits")
    if set(df["subject_id"]) != set().union(*sets.values()):
        errs.append("sujets du manifeste != sujets des partitions")
    return errs


def check_window_bounds(df: pd.DataFrame, window_frames: int, stride_frames: int) -> list[str]:
    errs = []
    for rid, g in df.groupby("recording_id"):
        g = g.sort_values("start_frame")
        if (g["start_frame"] < 0).any() or (g["end_frame"] > g["total_frames"]).any():
            errs.append(f"{rid}: fenetre hors bornes")
        if ((g["end_frame"] - g["start_frame"]) != window_frames).any():
            errs.append(f"{rid}: taille de fenetre != {window_frames}")
        if len(g) > 1 and (np.diff(g["start_frame"]) != stride_frames).any():
            errs.append(f"{rid}: stride != {stride_frames}")
    return errs


def check_alignment(df: pd.DataFrame, pdir, spec) -> list[str]:
    errs = []
    for cdir in df["cache_dir"].unique():
        fr = np.load(pdir / cdir / "frames.npy", mmap_mode="r")
        m = np.load(pdir / cdir / "meta.npz")
        ts, resp = m["frame_timestamps"], m["resp_aligned"]
        if not (fr.shape[0] == len(ts) == len(resp)):
            errs.append(f"{cdir}: longueurs frames/timestamps/cible differentes")
        if not np.isfinite(resp).all():
            errs.append(f"{cdir}: cible non finie")
        if not np.allclose(ts, np.arange(len(ts)) / spec.target_fps):
            errs.append(f"{cdir}: timestamps hors grille target_fps")
        if tuple(fr.shape[1:]) != (*spec.resolution, spec.channels):
            errs.append(f"{cdir}: forme frames {fr.shape[1:]} non conforme")
    return errs


def run_controls(cfg: dict, contract: dict, reports: dict) -> dict:
    spec = spec_from_contract(contract)
    pdir = processed_dir(cfg)
    df = pd.read_csv(pdir / "windows_with_splits.csv")
    checks = {
        "no_subject_leakage": check_no_leakage(df, reports["splits"]["subjects"]),
        "video_target_alignment": check_alignment(df, pdir, spec),
        "window_bounds": check_window_bounds(df, spec.window_frames, spec.stride_frames),
        "mask_integrity": [f"{r['recording_id']}: masque invalide" for r in reports["preprocessing"]["records"]
                           if r["mask_status"] == "invalid"],
        "contract_conformance": list(reports["compatibility"]["errors"]),
        "latency_budget_consistency": (
            [] if spec.stride_sec * 1000 + contract["latency_budget_ms"]["inference_target"]
            < contract["latency_budget_ms"]["alert_total"] else ["stride + inference_target >= budget d'alerte"]),
    }
    fallbacks = [r["recording_id"] for r in reports["preprocessing"]["records"] if r["mask_mode_used"] == "full_frame_fallback"]
    report = {"step": "controls", "all_passed": all(not v for v in checks.values()),
              "checks": {k: {"passed": not v, "errors": v[:20]} for k, v in checks.items()},
              "mask_fallback_recordings": fallbacks, "n_windows": int(len(df))}
    save_report(cfg, "controls", report)
    return report
