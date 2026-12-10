"""Etape 3 - Annotations : alignement HDF5 -> frames video, etiquettes et descripteurs de mouvement."""
from __future__ import annotations

import numpy as np

from ..config import load_json, processed_dir
from ..contract import spec_from_contract
from ..data.masks import resize_frame
from ..data.video_io import read_video_frames
from ..signal_utils import bandpass
from .common import motion_source_modality, save_report


def target_grid(video_duration, resp_duration, target_fps, max_duration=None):
    """Grille temporelle cible (s) commune video/signal : t_k = k / target_fps."""
    dur = min(video_duration, resp_duration)
    if max_duration:
        dur = min(dur, max_duration)
    n = int(np.floor(dur * target_fps + 1e-9))
    return np.arange(n) / target_fps


def resp_on_grid(signal, fs, t0, grid, resp_offset_sec=0.0, video_offset_sec=0.0):
    """Signal respiratoire interpole sur la grille de frames (decalages parametrables)."""
    t_sig = t0 + np.arange(signal.size) / fs + resp_offset_sec - video_offset_sec
    return np.interp(grid, t_sig, signal)


def compute_motion_descriptors(gray: np.ndarray, fps: float) -> np.ndarray:
    """gray : (N, h, w) float [0,1]. Retourne (N, 3) = [amplitude, velocite, deplacement_trajectoire].

    amplitude : |difference inter-frames| moyenne ; velocite : vitesse du centroide (largeur/s) ;
    deplacement : distance du centroide a sa position mediane (fraction de largeur).
    """
    n, h, w = gray.shape
    amp = np.zeros(n)
    amp[1:] = np.abs(np.diff(gray, axis=0)).mean(axis=(1, 2))
    wts = np.clip(gray - gray.mean(axis=(1, 2), keepdims=True), 0, None) + 1e-8
    yy, xx = np.mgrid[0:h, 0:w]
    cx = (wts * xx).sum((1, 2)) / wts.sum((1, 2)) / w
    cy = (wts * yy).sum((1, 2)) / wts.sum((1, 2)) / w  # normalise par la largeur (isotrope)
    c = np.stack([cx, cy], 1)
    vel = np.zeros(n)
    vel[1:] = np.linalg.norm(np.diff(c, axis=0), axis=1) * fps
    disp = np.linalg.norm(c - np.median(c, axis=0), axis=1)
    return np.stack([amp, vel, disp], 1)


def load_motion_labels(ann_path, timestamps, ann_cfg):
    """Etiquette par frame (0/1) depuis les segments annotes. Retourne (labels, disponible)."""
    labels = np.zeros(len(timestamps), dtype=np.int64)
    if ann_path is None:
        return labels, False
    ann = load_json(ann_path)
    segs = ann.get(ann_cfg["segments_key"])
    if segs is None:
        return labels, False
    for s in segs:
        a, b = s[ann_cfg["start_key"]], s[ann_cfg["end_key"]]
        labels[(timestamps >= a) & (timestamps < b)] = int(s.get("label", 1))
    return labels, True


def run_annotations(cfg: dict, contract: dict, reports: dict) -> dict:
    spec = spec_from_contract(contract)
    al = cfg["dataset"]["alignment"]
    size = int(cfg["preprocessing"]["motion_descriptor_size"])
    out_dir = processed_dir(cfg) / "aligned"
    out_dir.mkdir(parents=True, exist_ok=True)
    src = motion_source_modality(spec.modality)
    recs = []
    for a in reports["cleaning"]["accepted"]:
        grid = target_grid(a["video_duration_sec"], a["resp_duration_sec"], spec.target_fps,
                           cfg["preprocessing"].get("max_duration_sec"))
        cl = np.load(a["cleaned_path"])
        sig = bandpass(cl["signal"], float(cl["fs_hz"]), al["resp_bandpass_hz"])
        resp = resp_on_grid(sig, float(cl["fs_hz"]), float(cl["t0"]), grid,
                            al["resp_offset_sec"], al["video_offset_sec"])
        resp = resp / (np.std(resp) + 1e-8)  # echelle par enregistrement
        frames, _, ts_src = read_video_frames(
            a["paths"][src], target_times=grid, gray=True, offset_sec=al["video_offset_sec"],
            frame_fn=lambda f: resize_frame(f[..., None] if f.ndim == 2 else f, (size, size))[..., 0])
        dyn = compute_motion_descriptors(frames.astype(np.float32) / 255.0, spec.target_fps)
        labels, avail = load_motion_labels(a["paths"]["annotations"], grid, cfg["dataset"]["annotations"])
        path = out_dir / f"{a['recording_id']}.npz"
        np.savez(path, frame_timestamps=grid, source_timestamps=ts_src, resp_aligned=resp.astype(np.float32),
                 motion_label_frame=labels, motion_dynamics_frame=dyn.astype(np.float32))
        recs.append({**a, "aligned_path": str(path), "n_frames": int(grid.size), "labels_available": avail,
                     "positive_frame_fraction": float(labels.mean()),
                     "max_time_misalignment_sec": float(np.max(np.abs(ts_src - grid)))})
    report = {"step": "annotations", "n_recordings": len(recs),
              "n_with_labels": int(sum(r["labels_available"] for r in recs)),
              "alignment": al, "records": recs}
    save_report(cfg, "annotations", report)
    return report
