"""Calcule la part de poses plausibles a partir d'un ou deux fichiers review_pose.csv remplis a la main.

Usage :
    python scripts/score_pose_review.py data/demo5min/_review/review_pose_membre1.csv
    python scripts/score_pose_review.py membre1.csv membre2.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

VALID_LABELS = {"oui", "non", "partiel"}


def _normalize_label(raw: str) -> str:
    v = (raw or "").strip().lower()
    if v in ("o", "yes", "y", "oui"):
        return "oui"
    if v in ("n", "no", "non"):
        return "non"
    if v in ("p", "partial", "partiel", "partielle"):
        return "partiel"
    return ""


def load_review_csv(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append({
                "temps": float(row["temps"]),
                "confiance": float(row["confiance"]),
                "label": _normalize_label(row.get("plausible_oui_non_partiel", "")),
            })
    return rows


def score_single_review(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    filled = [r for r in rows if r["label"] in VALID_LABELS]
    n_filled = len(filled)
    n_oui = sum(1 for r in filled if r["label"] == "oui")
    n_partiel = sum(1 for r in filled if r["label"] == "partiel")
    n_non = sum(1 for r in filled if r["label"] == "non")
    denom = max(n_filled, 1)
    return {
        "n_total": total,
        "n_filled": n_filled,
        "n_missing": total - n_filled,
        "oui": n_oui,
        "partiel": n_partiel,
        "non": n_non,
        "plausible_strict_oui_pct": round(100.0 * n_oui / denom, 2) if n_filled else None,
        "plausible_oui_ou_partiel_pct": round(100.0 * (n_oui + n_partiel) / denom, 2) if n_filled else None,
        "non_plausible_pct": round(100.0 * n_non / denom, 2) if n_filled else None,
    }


def score_dual_review(
    rows_a: Sequence[Mapping[str, Any]],
    rows_b: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    map_a = {round(float(r["temps"]), 2): r["label"] for r in rows_a if r["label"] in VALID_LABELS}
    map_b = {round(float(r["temps"]), 2): r["label"] for r in rows_b if r["label"] in VALID_LABELS}
    common = sorted(set(map_a.keys()) & set(map_b.keys()))
    if not common:
        return {"n_common": 0, "exact_agreement_pct": None, "cohen_kappa": None}

    agree = sum(1 for t in common if map_a[t] == map_b[t])
    po = agree / len(common)
    # Kappa de Cohen sur 3 classes (oui, partiel, non)
    pe = 0.0
    for lbl in ("oui", "partiel", "non"):
        pa = sum(1 for t in common if map_a[t] == lbl) / len(common)
        pb = sum(1 for t in common if map_b[t] == lbl) / len(common)
        pe += pa * pb
    kappa = (po - pe) / (1.0 - pe) if abs(1.0 - pe) > 1e-9 else 1.0
    both_oui = sum(1 for t in common if map_a[t] == "oui" and map_b[t] == "oui")
    both_oui_or_partiel = sum(
        1 for t in common if map_a[t] in ("oui", "partiel") and map_b[t] in ("oui", "partiel")
    )
    return {
        "n_common": len(common),
        "exact_agreement_pct": round(100.0 * po, 2),
        "cohen_kappa": round(float(kappa), 4),
        "consensus_strict_oui_pct": round(100.0 * both_oui / len(common), 2),
        "consensus_oui_ou_partiel_pct": round(100.0 * both_oui_or_partiel / len(common), 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Calcule la part de poses plausibles depuis review_pose.csv.")
    ap.add_argument("csv_files", nargs="+", help="1 ou 2 fichiers review_pose.csv remplis a la main.")
    args = ap.parse_args()

    loaded = [load_review_csv(p) for p in args.csv_files]
    out: dict[str, Any] = {
        "files": [
            {"path": str(p), "stats": score_single_review(rows)}
            for p, rows in zip(args.csv_files, loaded)
        ]
    }
    if len(loaded) >= 2:
        out["inter_annotator"] = score_dual_review(loaded[0], loaded[1])
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
