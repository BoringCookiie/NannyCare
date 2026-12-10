"""Lecture et validation du contrat d'interface video (v0)."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np


def spec_from_contract(contract: dict) -> SimpleNamespace:
    w = contract["windowing"]
    fps = float(w["target_fps"])
    window_frames = int(round(float(w["window_sec"]) * fps))
    stride_frames = int(round(float(w["stride_sec"]) * fps))
    modality = contract["input"]["modality"]
    return SimpleNamespace(
        target_fps=fps,
        window_sec=float(w["window_sec"]),
        stride_sec=float(w["stride_sec"]),
        window_frames=window_frames,
        stride_frames=stride_frames,
        modality=modality,
        channels=int(contract["input"]["channels"][modality]),
        resolution=tuple(int(x) for x in contract["input"]["resolution"]),
        rate_range=tuple(contract["targets"]["resp_rate_bpm"]["valid_range"]),
        num_classes=int(contract["targets"]["motion_label"]["num_classes"]),
        version=contract["contract_version"],
    )


def check_contract_consistency(contract: dict) -> list[str]:
    errs = []
    w = contract["windowing"]
    s = spec_from_contract(contract)
    if "window_frames" in w and int(w["window_frames"]) != s.window_frames:
        errs.append("windowing.window_frames incoherent avec window_sec*target_fps")
    if "stride_frames" in w and int(w["stride_frames"]) != s.stride_frames:
        errs.append("windowing.stride_frames incoherent avec stride_sec*target_fps")
    if s.modality not in contract["input"]["channels"]:
        errs.append(f"modalite inconnue: {s.modality}")
    if s.stride_frames < 1 or s.window_frames < 1:
        errs.append("fenetre/stride < 1 frame")
    return errs


def validate_input_batch(batch_video, targets: dict, contract: dict) -> list[str]:
    """Verifie un batch (video, cibles) contre le contrat. Retourne la liste d'erreurs."""
    import torch

    s = spec_from_contract(contract)
    errs = []
    v = batch_video
    if v.dtype != torch.float32:
        errs.append(f"video dtype {v.dtype} != float32")
    if v.ndim != 5:
        return errs + [f"video ndim {v.ndim} != 5 (B,T,C,H,W)"]
    B, T, C, H, W = v.shape
    if T != s.window_frames:
        errs.append(f"T={T} != {s.window_frames}")
    if C != s.channels:
        errs.append(f"C={C} != {s.channels}")
    if (H, W) != s.resolution:
        errs.append(f"(H,W)={(H, W)} != {s.resolution}")
    if not torch.isfinite(v).all():
        errs.append("video contient NaN/Inf")
    expected = {
        "motion_label": ((B,), torch.int64),
        "motion_dynamics": ((B, 3), torch.float32),
        "resp_rate_bpm": ((B,), torch.float32),
        "resp_rate_valid": ((B,), torch.float32),
        "resp_activity": ((B,), torch.float32),
        "resp_signal": ((B, T), torch.float32),
    }
    for k, (shape, dt) in expected.items():
        if k not in targets:
            errs.append(f"cible manquante: {k}")
            continue
        t = targets[k]
        if tuple(t.shape) != shape:
            errs.append(f"{k}: shape {tuple(t.shape)} != {shape}")
        if t.dtype != dt:
            errs.append(f"{k}: dtype {t.dtype} != {dt}")
        if t.is_floating_point() and not torch.isfinite(t).all():
            errs.append(f"{k}: NaN/Inf")
    return errs


def validate_model_outputs(outputs: dict, batch_size: int, num_frames: int, num_classes: int = 2) -> list[str]:
    expected = {
        "motion_logits": (batch_size, num_classes),
        "motion_dynamics": (batch_size, 3),
        "resp_rate_bpm": (batch_size,),
        "resp_activity_logit": (batch_size,),
        "resp_waveform": (batch_size, num_frames),
    }
    errs = []
    for k, shape in expected.items():
        if k not in outputs:
            errs.append(f"sortie manquante: {k}")
        elif tuple(outputs[k].shape) != shape:
            errs.append(f"{k}: shape {tuple(outputs[k].shape)} != {shape}")
    return errs


def build_pole3_payloads(outputs: dict, metas: dict, latency_ms: float, contract: dict) -> list[dict]:
    """Construit un message Pole 3 par fenetre du batch.

    `metas` : dict de listes (recording_id, subject_id, start_sec, end_sec).
    Les regles d'alerte sont des PLACEHOLDERS techniques (non cliniques).
    """
    import torch

    rules = contract["alert_rules"]
    probs = torch.softmax(outputs["motion_logits"].float(), dim=-1)[:, 1].detach().cpu().numpy()
    act = torch.sigmoid(outputs["resp_activity_logit"].float()).detach().cpu().numpy()
    dyn = outputs["motion_dynamics"].detach().cpu().numpy()
    rr = outputs["resp_rate_bpm"].detach().cpu().numpy()
    payloads = []
    for i in range(len(probs)):
        reasons = []
        if probs[i] >= rules["abnormal_motion_prob_threshold"]:
            reasons.append("abnormal_motion")
        if act[i] < rules["resp_activity_prob_threshold"]:
            reasons.append("low_resp_activity")
        payloads.append(
            {
                "contract_version": contract["contract_version"],
                "recording_id": str(metas["recording_id"][i]),
                "subject_id": str(metas["subject_id"][i]),
                "window_start_sec": float(metas["start_sec"][i]),
                "window_end_sec": float(metas["end_sec"][i]),
                "abnormal_motion_prob": float(probs[i]),
                "abnormal_motion_label": int(probs[i] >= rules["abnormal_motion_prob_threshold"]),
                "motion_metrics": {
                    "amplitude": float(dyn[i][0]),
                    "velocity": float(dyn[i][1]),
                    "trajectory_disp": float(dyn[i][2]),
                },
                "resp_rate_bpm": float(rr[i]),
                "resp_activity_prob": float(act[i]),
                "alert_trigger": bool(reasons),
                "alert_reasons": reasons,
                "inference_latency_ms": float(latency_ms),
            }
        )
    return payloads


def validate_pole3_payload(payload: dict, contract: dict) -> list[str]:
    errs = []
    for k in contract["pole3_payload"]["required_keys"]:
        if k not in payload:
            errs.append(f"cle manquante: {k}")
    if errs:
        return errs
    if payload["contract_version"] != contract["contract_version"]:
        errs.append("contract_version differente")
    mm = payload["motion_metrics"]
    for k in contract["pole3_payload"]["motion_metrics_keys"]:
        if k not in mm:
            errs.append(f"motion_metrics.{k} manquant")
    if not (0.0 <= payload["abnormal_motion_prob"] <= 1.0):
        errs.append("abnormal_motion_prob hors [0,1]")
    if not (0.0 <= payload["resp_activity_prob"] <= 1.0):
        errs.append("resp_activity_prob hors [0,1]")
    if not payload["window_end_sec"] > payload["window_start_sec"]:
        errs.append("fenetre temporelle invalide")
    if not np.isfinite(payload["resp_rate_bpm"]):
        errs.append("resp_rate_bpm non fini")
    if not isinstance(payload["alert_trigger"], bool):
        errs.append("alert_trigger doit etre bool")
    return errs
