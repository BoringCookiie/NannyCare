"""Etape 3.2 — Depouillement en aveugle A/B, kappa inter-annotateurs, posture vue vs modele et regle de decision.

Usage (apres remplissage manuel par 2 membres de l'equipe) :
    python scripts/score_ab_pose_review.py review_ab_membre1.csv review_ab_membre2.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from nannycare.demo5min_v0 import DEFAULT_DEMO5MIN_CONFIG, evaluate_roi_decision_rule, load_demo5min_config

DEMO_DIR = ROOT / "data/demo_5min"
DEFAULT_KEY_PATH = ROOT / "data/demo5min/_review/ab_key_DO_NOT_OPEN_BEFORE_REVIEW.json"


def _norm_plaus(raw: str) -> str:
    v = (raw or "").strip().lower()
    if v in ("o", "oui", "yes", "y"):
        return "oui"
    if v in ("p", "partiel", "partielle", "partial"):
        return "partiel"
    if v in ("n", "non", "no"):
        return "non"
    return ""


def _norm_posture(raw: str) -> str:
    v = (raw or "").strip().lower().replace("ô", "o").replace("é", "e")
    if v in ("dos", "supine"):
        return "dos"
    if v in ("cote", "side"):
        return "cote"
    if v in ("ventre", "prone"):
        return "ventre"
    if v in ("incertain", "inconnue", "?", "unsure"):
        return "incertain"
    return ""


def _cohen_kappa(labels_a: Sequence[str], labels_b: Sequence[str], classes: Sequence[str]) -> float | None:
    if not labels_a or len(labels_a) != len(labels_b):
        return None
    n = len(labels_a)
    po = sum(1 for a, b in zip(labels_a, labels_b) if a == b) / n
    pe = sum(
        (sum(1 for a in labels_a if a == c) / n) * (sum(1 for b in labels_b if b == c) / n)
        for c in classes
    )
    return round(float((po - pe) / (1.0 - pe)) if abs(1.0 - pe) > 1e-9 else 1.0, 4)


def load_ab_csv(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            rows.append({
                "temps": int(round(float(r["temps"]))),
                "A": _norm_plaus(r.get("A_plausible_oui_partiel_non", "")),
                "B": _norm_plaus(r.get("B_plausible_oui_partiel_non", "")),
                "posture_vue": _norm_posture(r.get("posture_vue_dos_cote_ventre_incertain", "")),
            })
    return rows


def score_ab_reviews(
    annotator_rows: Sequence[Sequence[Mapping[str, Any]]],
    key_entries: Sequence[Mapping[str, Any]],
    journal_full: Mapping[str, Any],
    journal_roi: Mapping[str, Any],
    min_score_rel: float = 0.30,
    min_gain_pts: float = 20.0,
) -> dict[str, Any]:
    key_by_t = {int(k["temps"]): (str(k["A"]), str(k["B"])) for k in key_entries}

    # Unblind par annotateur -> dict[variant][temps] = label
    unblinded: list[dict[str, dict[int, str]]] = []
    postures_vue: list[dict[int, str]] = []
    for rows in annotator_rows:
        uv: dict[str, dict[int, str]] = {"full": {}, "roi": {}}
        pv: dict[int, str] = {}
        for r in rows:
            t = int(r["temps"])
            if t not in key_by_t:
                continue
            a_var, b_var = key_by_t[t]
            if r["A"]:
                uv[a_var][t] = r["A"]
            if r["B"]:
                uv[b_var][t] = r["B"]
            if r["posture_vue"]:
                pv[t] = r["posture_vue"]
        unblinded.append(uv)
        postures_vue.append(pv)

    # Moyenne des parts "oui + partiel" sur les annotateurs
    def _variant_plausible(var: str) -> dict[str, Any]:
        per_ann = []
        for uv in unblinded:
            vals = list(uv[var].values())
            if not vals:
                continue
            n_ok = sum(1 for v in vals if v in ("oui", "partiel"))
            n_oui = sum(1 for v in vals if v == "oui")
            per_ann.append({
                "n": len(vals),
                "oui_pct": round(100.0 * n_oui / len(vals), 2),
                "oui_ou_partiel_pct": round(100.0 * n_ok / len(vals), 2),
            })
        mean_op = round(float(np.mean([a["oui_ou_partiel_pct"] for a in per_ann])), 2) if per_ann else None
        return {"per_annotator": per_ann, "mean_oui_ou_partiel_pct": mean_op}

    pl_full = _variant_plausible("full")
    pl_roi = _variant_plausible("roi")

    # Accord inter-annotateurs (kappa de Cohen) si >= 2 annotateurs
    inter_ann: dict[str, Any] = {}
    if len(unblinded) >= 2:
        for var in ("full", "roi"):
            common_t = sorted(set(unblinded[0][var]) & set(unblinded[1][var]))
            la = [unblinded[0][var][t] for t in common_t]
            lb = [unblinded[1][var][t] for t in common_t]
            inter_ann[f"pose_{var}_kappa"] = _cohen_kappa(la, lb, ("oui", "partiel", "non"))
            inter_ann[f"pose_{var}_exact_pct"] = round(100.0 * sum(a == b for a, b in zip(la, lb)) / max(len(common_t), 1), 2) if common_t else None
        common_p = sorted(set(postures_vue[0]) & set(postures_vue[1]))
        pa = [postures_vue[0][t] for t in common_p]
        pb = [postures_vue[1][t] for t in common_p]
        inter_ann["posture_vue_kappa"] = _cohen_kappa(pa, pb, ("dos", "cote", "ventre", "incertain"))

    # Correspondance posture vue (humaine, hors "incertain" et "cote" absente du modele) vs classe du modele
    def _posture_match(journal: Mapping[str, Any]) -> dict[str, Any]:
        rec_by_t = {int(round(float(r["timestamp"]))): r for r in journal.get("records", [])}
        # Utiliser le consensus humain (ou annotateur 0 si 1 seul)
        ref_vue: dict[int, str] = {}
        if len(postures_vue) >= 2:
            for t in set(postures_vue[0]) & set(postures_vue[1]):
                if postures_vue[0][t] == postures_vue[1][t]:
                    ref_vue[t] = postures_vue[0][t]
        elif postures_vue:
            ref_vue = dict(postures_vue[0])

        eval_pairs = [(t, lbl) for t, lbl in sorted(ref_vue.items()) if lbl in ("dos", "ventre")]
        n_cote = sum(1 for lbl in ref_vue.values() if lbl == "cote")
        n_inc = sum(1 for lbl in ref_vue.values() if lbl == "incertain")
        matches = 0
        for t, lbl in eval_pairs:
            p = (rec_by_t.get(t) or {}).get("posture") or {}
            if p.get("valid") and p.get("classe") == lbl:
                matches += 1
        return {
            "n_evaluable_dos_ventre": len(eval_pairs),
            "n_cote_hors_modele": n_cote,
            "n_incertain": n_inc,
            "model_match_count": matches,
            "model_match_pct": round(100.0 * matches / len(eval_pairs), 2) if eval_pairs else None,
            "note": "n <= 30, un seul bebe, resultat purement indicatif",
        }

    # Nombre moyen de points a score >= 0.30 sur les 30 instants
    def _mean_pts_ge03(journal: Mapping[str, Any]) -> float:
        rec_by_t = {int(round(float(r["timestamp"]))): r for r in journal.get("records", [])}
        vals = [
            sum(1 for pt in (rec_by_t[t].get("pose") or {}).get("keypoints_17", []) if float(pt[2]) >= min_score_rel)
            if t in rec_by_t and rec_by_t[t].get("pose_valid") else 0
            for t in key_by_t
        ]
        return round(float(np.mean(vals)), 3) if vals else 0.0

    mpts_full = _mean_pts_ge03(journal_full)
    mpts_roi = _mean_pts_ge03(journal_roi)

    decision = None
    if pl_full["mean_oui_ou_partiel_pct"] is not None and pl_roi["mean_oui_ou_partiel_pct"] is not None:
        decision = evaluate_roi_decision_rule(
            plausible_full_pct=pl_full["mean_oui_ou_partiel_pct"],
            plausible_roi_pct=pl_roi["mean_oui_ou_partiel_pct"],
            mean_pts_ge_030_full=mpts_full,
            mean_pts_ge_030_roi=mpts_roi,
            min_gain_pts=min_gain_pts,
        )

    return {
        "plausible_full": pl_full,
        "plausible_roi": pl_roi,
        "mean_pts_ge_030_full_30_instants": mpts_full,
        "mean_pts_ge_030_roi_30_instants": mpts_roi,
        "inter_annotator": inter_ann,
        "posture_match_full": _posture_match(journal_full),
        "posture_match_roi": _posture_match(journal_roi),
        "decision": decision,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Depouille review_pose_ab.csv et applique la regle de decision ROI.")
    ap.add_argument("csv_files", nargs="+", help="1 ou 2 fichiers review_pose_ab.csv remplis.")
    ap.add_argument("--key", type=str, default=str(DEFAULT_KEY_PATH))
    ap.add_argument("--demo-dir", type=str, default=str(DEMO_DIR))
    args = ap.parse_args()

    cfg, _ = load_demo5min_config(DEFAULT_DEMO5MIN_CONFIG)
    key_data = json.loads(Path(args.key).read_text(encoding="utf-8"))
    j_full = json.loads((Path(args.demo_dir) / "journal.json").read_text(encoding="utf-8"))
    j_roi = json.loads((Path(args.demo_dir) / "journal_roi.json").read_text(encoding="utf-8"))
    ann_rows = [load_ab_csv(p) for p in args.csv_files]

    out = score_ab_reviews(
        annotator_rows=ann_rows,
        key_entries=key_data["entries"],
        journal_full=j_full,
        journal_roi=j_roi,
        min_score_rel=float(cfg["display"]["min_keypoint_score_reliable"]),
        min_gain_pts=float(cfg["roi_berceau_protocol"]["min_plausible_gain_pct_pts"]),
    )
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
