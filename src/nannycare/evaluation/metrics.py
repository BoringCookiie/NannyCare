"""Metriques : precision, rappel, erreur de frequence respiratoire, latence d'inference."""
from __future__ import annotations

import time

import numpy as np
import torch

from ..config import artifacts_dir, reports_dir, save_json
from ..contract import spec_from_contract


def binary_prf(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true).astype(int), np.asarray(y_pred).astype(int)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    # Metriques equilibrees + classe negative (pause : y == 0)
    spec = tn / (tn + fp) if (tn + fp) else None
    bal_acc = 0.5 * (r + spec) if (spec is not None and (tp + fn) > 0) else None
    p_neg = tn / (tn + fn) if (tn + fn) else 0.0
    r_neg = spec if spec is not None else 0.0
    f1_neg = 2 * p_neg * r_neg / (p_neg + r_neg) if (p_neg + r_neg) else 0.0
    acc = (tp + tn) / max(len(y_true), 1)
    return {
        "precision": p, "recall": r, "f1": f1, "accuracy": acc,
        "balanced_accuracy": bal_acc, "specificity_pause": spec, "f1_pause": f1_neg if spec is not None else None,
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "n_positive": int((y_true == 1).sum()), "n_negative": int((y_true == 0).sum()), "n": int(len(y_true)),
    }


def activity_metrics(y_true, y_pred) -> dict:
    """Ne rapporte pas de score d'activite sans classe negative (pause) effective dans le test."""
    m = binary_prf(y_true, y_pred)
    if m["n_negative"] == 0:
        return {
            "status": "N/A",
            "reason": "aucune classe negative (pause) effective dans le split test",
            "confusion": m["confusion"], "n_positive": m["n_positive"], "n_negative": 0, "n": m["n"],
        }
    return m


def rate_error_metrics(pred, ref, valid) -> dict:
    pred, ref, valid = np.asarray(pred), np.asarray(ref), np.asarray(valid) > 0.5
    n = int(valid.sum())
    if n == 0:
        return {"n_valid": 0, "mae_bpm": None, "rmse_bpm": None, "within_3bpm": None, "within_5bpm": None, "pearson": None}
    e = pred[valid] - ref[valid]
    pear = None
    if n > 2 and np.std(pred[valid]) > 1e-6 and np.std(ref[valid]) > 1e-6:
        pear = float(np.corrcoef(pred[valid], ref[valid])[0, 1])
    return {"n_valid": n, "mae_bpm": float(np.abs(e).mean()), "rmse_bpm": float(np.sqrt((e ** 2).mean())),
            "within_3bpm": float((np.abs(e) <= 3).mean()), "within_5bpm": float((np.abs(e) <= 5).mean()), "pearson": pear}


@torch.no_grad()
def evaluate_model(model, loader, device, contract, motion_threshold: float = 0.5,
                   motion_labels_available: bool = True) -> dict:
    model.eval()
    acc = {k: [] for k in ("p_motion", "y_motion", "p_act", "y_act", "rr_p", "rr_t", "rr_v", "dyn_p", "dyn_t")}
    for x, tgt, _ in loader:
        out = model(x.to(device))
        acc["p_motion"].append(torch.softmax(out["motion_logits"], -1)[:, 1].cpu())
        acc["y_motion"].append(tgt["motion_label"])
        acc["p_act"].append(torch.sigmoid(out["resp_activity_logit"]).cpu())
        acc["y_act"].append(tgt["resp_activity"])
        acc["rr_p"].append(out["resp_rate_bpm"].cpu())
        acc["rr_t"].append(tgt["resp_rate_bpm"])
        acc["rr_v"].append(tgt["resp_rate_valid"])
        acc["dyn_p"].append(out["motion_dynamics"].cpu())
        acc["dyn_t"].append(tgt["motion_dynamics"])
    a = {k: torch.cat(v).numpy() for k, v in acc.items()}
    names = contract["targets"]["motion_dynamics"]["names"]
    return {
        "n_windows": int(len(a["y_motion"])),
        "abnormal_motion": (binary_prf(a["y_motion"], a["p_motion"] >= motion_threshold) if motion_labels_available
                            else {"status": "N/A", "reason": "etiquettes de mouvement anormal TBD (aucune annotation fournie)"}),
        "resp_activity": activity_metrics(a["y_act"], a["p_act"] >= 0.5),
        "resp_rate": rate_error_metrics(a["rr_p"], a["rr_t"], a["rr_v"]),
        "motion_dynamics_mae": {n: float(np.abs(a["dyn_p"][:, i] - a["dyn_t"][:, i]).mean()) for i, n in enumerate(names)},
    }


@torch.no_grad()
def benchmark_latency(model, sample: torch.Tensor, contract: dict, warmup: int = 5, runs: int = 20) -> dict:
    """Latence d'inference d'UNE fenetre (batch 1)."""
    model.eval()
    for _ in range(warmup):
        model(sample)
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        model(sample)
        times.append((time.perf_counter() - t0) * 1000.0)
    t = np.asarray(times)
    spec = spec_from_contract(contract)
    budget = contract["latency_budget_ms"]
    p95 = float(np.percentile(t, 95))
    worst_delay = spec.stride_sec * 1000.0 + p95
    return {
        "metric_label": "latence du modele temporel, CPU de developpement",
        "system_budget_note": "Le budget de 2 s concerne la chaine complete (camera, qualite, pose, visage, temporalite, fusion) et n'est pas encore mesure.",
        "mean_ms": float(t.mean()), "p50_ms": float(np.percentile(t, 50)), "p95_ms": p95,
        "p99_ms": float(np.percentile(t, 99)), "windows_per_sec": float(1000.0 / t.mean()),
        "temporal_stride_plus_p95_ms": worst_delay,
        "worst_case_delay_ms": worst_delay,
        "meets_alert_budget": bool(worst_delay < budget["alert_total"]),
        "meets_inference_target": bool(p95 < budget["inference_target"]),
        "device": str(sample.device), "runs": runs,
    }


def write_evaluation_report(cfg: dict, metrics: dict, latency: dict, export: dict | None) -> None:
    save_json({"metrics": metrics, "latency": latency, "export": export},
              artifacts_dir(cfg) / "metrics" / "evaluation_metrics.json")
    m, rr = metrics["abnormal_motion"], metrics["resp_rate"]
    f = lambda v: "n/a" if v is None else f"{v:.3f}"
    if "status" in m:
        motion_lines = ["## Mouvement anormal", f"- N/A : {m['reason']}"]
    else:
        motion_lines = [
            f"## Mouvement anormal (test, {m['n']} fenetres, {m['n_positive']} positives)",
            f"- precision {f(m['precision'])} | rappel {f(m['recall'])} | F1 {f(m['f1'])} | exactitude {f(m['accuracy'])}",
            f"- matrice de confusion : {m['confusion']}"]
    act = metrics["resp_activity"]
    if "status" in act:
        act_lines = ["## Activite respiratoire", f"- N/A : {act['reason']} (matrice : {act['confusion']})"]
    else:
        act_lines = [
            f"## Activite respiratoire ({act['n_positive']} actives, {act['n_negative']} pauses)",
            f"- balanced_accuracy {f(act['balanced_accuracy'])} | F1 classe pause {f(act['f1_pause'])} | specificite pause {f(act['specificity_pause'])}",
            f"- matrice de confusion complete : {act['confusion']}",
        ]
    ds_name = cfg["dataset"]["name"]
    lines = [
        f"# Rapport d'evaluation - Pole 3 ({ds_name})", "",
        f"> Dataset : **{ds_name}** | contrat v{cfg.get('_contract_version', '1.0.0')} | seed {cfg['seed']}.", "",
        *motion_lines, "",
        *act_lines, "",
        f"## Frequence respiratoire vs reference HDF5 ({rr['n_valid']} fenetres valides)",
        f"- MAE {f(rr['mae_bpm'])} resp/min | RMSE {f(rr['rmse_bpm'])} | <=3 : {f(rr['within_3bpm'])} | <=5 : {f(rr['within_5bpm'])} | Pearson {f(rr['pearson'])}", "",
        "## Dynamique du mouvement (MAE)", *[f"- {k} : {v:.4f}" for k, v in metrics["motion_dynamics_mae"].items()], "",
        f"## Latence du modele temporel, CPU de developpement (1 fenetre, {latency['device']})",
        f"- moyenne {latency['mean_ms']:.1f} ms | p50 {latency['p50_ms']:.1f} | p95 {latency['p95_ms']:.1f} | p99 {latency['p99_ms']:.1f}",
        f"- **Reserve systeme** : le budget de 2 s concerne la chaine complete (camera, qualite, pose, visage, temporalite, fusion) et **n'est pas encore mesure** (seul le modele temporel sur CPU de developpement est mesure ici).",
    ]
    if export:
        lines += ["", "## Export embarque", "```json", __import__("json").dumps(export, indent=2, default=str), "```"]
    (reports_dir(cfg) / "evaluation_report.md").write_text("\n".join(lines), encoding="utf-8")
