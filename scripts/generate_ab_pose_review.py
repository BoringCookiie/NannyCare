"""Etape 3.2 — Generation des planches en aveugle A/B (seed 42) pour revue humaine par 2 annotateurs.

Ecrit UNIQUEMENT dans `data/demo5min/_review/` :
- `ab_sheets/t_XXXs_AB.jpg` : image A (gauche) et image B (droite) sans legende de methode ni alertes ;
- `review_pose_ab.csv` : feuille vierge a remplir a la main par 2 membres de l'equipe ;
- `ab_key_DO_NOT_OPEN_BEFORE_REVIEW.json` : cle A/B separee (seed 42), ouverte seulement apres remplissage.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import cv2
import numpy as np

from nannycare.demo5min_v0 import DEFAULT_DEMO5MIN_CONFIG, load_demo5min_config

COCO_EDGES = [
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
]

DEMO_DIR = ROOT / "data/demo_5min"
REVIEW_DIR = ROOT / "data/demo5min/_review"


def _draw_pose_for_ab(frame_rgb: np.ndarray, sample: dict[str, Any] | None, min_score: float = 0.30) -> np.ndarray:
    """Dessine le squelette avec les memes seuils d'affichage (score >= 0.30 pour os + points fiables)."""
    out = frame_rgb.copy()
    if not sample or not sample.get("valid"):
        return out
    pts = sample.get("keypoints_17") or []
    if len(pts) != 17:
        return out
    h, w = out.shape[:2]
    for i, j in COCO_EDGES:
        if float(pts[i][2]) >= min_score and float(pts[j][2]) >= min_score:
            p1 = (int(round(pts[i][0] * w)), int(round(pts[i][1] * h)))
            p2 = (int(round(pts[j][0] * w)), int(round(pts[j][1] * h)))
            cv2.line(out, p1, p2, (110, 231, 183), 2, cv2.LINE_AA)
    for k in range(17):
        if float(pts[k][2]) >= min_score:
            pk = (int(round(pts[k][0] * w)), int(round(pts[k][1] * h)))
            col = (244, 143, 177) if k <= 4 else (110, 231, 183)
            cv2.circle(out, pk, 5, col, -1, cv2.LINE_AA)
    return out


def generate_ab_review(
    config_path: Path = DEFAULT_DEMO5MIN_CONFIG,
    demo_dir: Path = DEMO_DIR,
    review_dir: Path = REVIEW_DIR,
) -> dict[str, Any]:
    cfg, _ = load_demo5min_config(config_path)
    proto = cfg["roi_berceau_protocol"]
    seed = int(proto["blind_ab_seed"])
    instants = [float(t) for t in proto["instants_sec"]]
    min_score = float(cfg["display"]["min_keypoint_score_reliable"])

    j_full = json.loads((demo_dir / "journal.json").read_text(encoding="utf-8"))
    j_roi = json.loads((demo_dir / "journal_roi.json").read_text(encoding="utf-8"))
    video_path = demo_dir / j_full["meta"]["video_filename"]

    p5_full = {round(float(p["timestamp"]), 1): p for p in j_full["pose_5hz"]}
    p5_roi = {round(float(p["timestamp"]), 1): p for p in j_roi["pose_5hz"]}

    rng = np.random.default_rng(seed)
    sheets_dir = review_dir / "ab_sheets"
    sheets_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 15.0
    n_vid = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    key_entries: list[dict[str, Any]] = []
    for t_sec in instants:
        f_idx = min(n_vid - 1, int(round(t_sec * fps)))
        cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
        ok, bgr = cap.read()
        if not ok:
            raise RuntimeError(f"Lecture impossible a t={t_sec}")
        orig_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        img_full = _draw_pose_for_ab(orig_rgb, p5_full.get(round(t_sec, 1)), min_score=min_score)
        img_roi = _draw_pose_for_ab(orig_rgb, p5_roi.get(round(t_sec, 1)), min_score=min_score)

        # Tirage en aveugle A/B (seed 42)
        if int(rng.integers(0, 2)) == 0:
            left_img, right_img = img_full, img_roi
            a_is, b_is = "full", "roi"
        else:
            left_img, right_img = img_roi, img_full
            a_is, b_is = "roi", "full"

        # Etiquette neutre uniquement : "A" et "B" + temps (zero legende methode, zero alerte)
        pa = cv2.resize(left_img, (640, 360), interpolation=cv2.INTER_AREA)
        pb = cv2.resize(right_img, (640, 360), interpolation=cv2.INTER_AREA)
        for pan, tag in ((pa, f"A — t={int(t_sec)}s"), (pb, f"B — t={int(t_sec)}s")):
            cv2.rectangle(pan, (0, 0), (190, 28), (18, 14, 30), -1)
            cv2.putText(pan, tag, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (250, 250, 255), 2, cv2.LINE_AA)

        sheet = np.concatenate([pa, pb], axis=1)
        out_jpg = sheets_dir / f"t_{int(t_sec):03d}s_AB.jpg"
        cv2.imwrite(str(out_jpg), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        key_entries.append({
            "temps": int(t_sec),
            "A": a_is,
            "B": b_is,
            "sheet": str(out_jpg.relative_to(ROOT)).replace("\\", "/") if out_jpg.is_relative_to(ROOT) else str(out_jpg),
        })
    cap.release()

    # Feuille CSV vierge (aucune alerte, aucune cle)
    csv_path = review_dir / "review_pose_ab.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "temps",
            "A_plausible_oui_partiel_non",
            "B_plausible_oui_partiel_non",
            "posture_vue_dos_cote_ventre_incertain",
        ])
        for item in key_entries:
            w.writerow([item["temps"], "", "", ""])

    # Cle separee (a n'ouvrir qu'apres remplissage)
    key_path = review_dir / "ab_key_DO_NOT_OPEN_BEFORE_REVIEW.json"
    key_payload = {
        "seed": seed,
        "n_instants": len(key_entries),
        "warning": "NE PAS OUVRIR AVANT LE REMPLISSAGE MANUEL DE review_pose_ab.csv PAR LES 2 ANNOTATEURS.",
        "entries": key_entries,
    }
    key_path.write_text(json.dumps(key_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return {
        "n_sheets": len(key_entries),
        "review_csv": str(csv_path),
        "key_file": str(key_path),
    }


def main() -> None:
    res = generate_ab_review()
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
