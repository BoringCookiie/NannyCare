"""Etape 3.1 — Trace interactif de la boite de berceau (camera fixe, 5 segments reels AIR).

Affiche la premiere frame (1280x720) de chacun des 5 segments reels (`clip_001`..`clip_005`)
avec `cv2.selectROI` (local uniquement), enregistre `roi_berceau` dans `configs/demo5min.yaml`,
et confirme la stabilite de la camera par superposition des 5 boites dans
`data/demo5min/_review/crib_boxes_overlay.jpg` + `crib_boxes_check.json`.

Usage :
    python scripts/pick_crib_box.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import cv2
import numpy as np
import yaml

from nannycare.demo5min_v0 import DEFAULT_DEMO5MIN_CONFIG, load_demo5min_config
from nannycare.demo_export_v0 import letterbox_frame_rgb

REVIEW_DIR = ROOT / "data/demo5min/_review"


def _box_iou_xywh(a: Sequence[float], b: Sequence[float]) -> float:
    ax0, ay0, aw, ah = [float(v) for v in a[:4]]
    bx0, by0, bw, bh = [float(v) for v in b[:4]]
    ax1, ay1 = ax0 + aw, ay0 + ah
    bx1, by1 = bx0 + bw, by0 + bh
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    union = max(0.0, aw * ah) + max(0.0, bw * bh) - inter
    return float(inter / union) if union > 1e-6 else 0.0


def _update_yaml_roi_berceau(config_path: Path, roi_map: Mapping[str, list[int]]) -> None:
    """Met a jour uniquement la section `roi_berceau` en fin de `configs/demo5min.yaml` en preservant le reste."""
    txt = config_path.read_text(encoding="utf-8")
    marker = "\nroi_berceau:"
    block_lines = ["roi_berceau:"]
    for cid, box in roi_map.items():
        block_lines.append(f"  {cid}: [{int(box[0])}, {int(box[1])}, {int(box[2])}, {int(box[3])}]")
    new_block = "\n" + "\n".join(block_lines) + "\n"

    idx = txt.find(marker)
    if idx != -1:
        updated = txt[:idx] + new_block
    else:
        updated = txt.rstrip() + "\n" + new_block
    # Valider que le YAML reste strictement parsable
    parsed = yaml.safe_load(updated)
    if not isinstance(parsed, dict) or "roi_berceau" not in parsed:
        raise ValueError("Echec validation YAML apres mise a jour de roi_berceau")
    config_path.write_text(updated, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Trace la boite de berceau (1280x720) sur les 5 clips reels AIR.")
    ap.add_argument("--config", type=str, default=str(DEFAULT_DEMO5MIN_CONFIG))
    ap.add_argument(
        "--boxes-json",
        type=str,
        default=None,
        help="Optionnel (tests uniquement) : chemin JSON fournissant les boites sans fenetre GUI.",
    )
    args = ap.parse_args()

    cfg_path = Path(args.config)
    cfg, _ = load_demo5min_config(cfg_path)
    dst_w = int(cfg["export_width"])
    dst_h = int(cfg["export_height"])
    clips = cfg["source_sequence"]["clips"]

    first_frames_rgb: dict[str, np.ndarray] = {}
    for cl in clips:
        vp = ROOT / cl["video"]
        cap = cv2.VideoCapture(str(vp))
        ok, bgr = cap.read()
        cap.release()
        if not ok:
            raise RuntimeError(f"Impossible de lire la premiere frame de {vp}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        canvas, _ = letterbox_frame_rgb(rgb, dst_w=dst_w, dst_h=dst_h)
        first_frames_rgb[cl["id"]] = canvas

    roi_map: dict[str, list[int]] = {}
    if args.boxes_json:
        raw_boxes = json.loads(Path(args.boxes_json).read_text(encoding="utf-8"))
        for cl in clips:
            cid = cl["id"]
            b = raw_boxes[cid]
            roi_map[cid] = [int(b[0]), int(b[1]), int(b[2]), int(b[3])]
    else:
        print("=== Trace interactif de la boite berceau/bebe (1280x720) ===")
        print("Instructions : tracez le rectangle a la souris puis ENTREE ou ESPACE pour valider.")
        print("Sur les clips 2..5, appuyer sur C ou ESC sans tracer reutilise la boite du clip precedent.")
        prev_box: list[int] | None = None
        for idx_c, cl in enumerate(clips):
            cid = cl["id"]
            disp_bgr = cv2.cvtColor(first_frames_rgb[cid], cv2.COLOR_RGB2BGR)
            if prev_box is not None:
                px, py, pw, ph = prev_box
                cv2.rectangle(disp_bgr, (px, py), (px + pw, py + ph), (0, 220, 255), 1)
                cv2.putText(
                    disp_bgr,
                    f"{cid} — Tracez ou ESC pour reutiliser [{px},{py},{pw},{ph}]",
                    (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 220, 255), 2, cv2.LINE_AA,
                )
            else:
                cv2.putText(
                    disp_bgr,
                    f"{cid} — Tracez la boite berceau/bebe puis ENTREE",
                    (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 255, 180), 2, cv2.LINE_AA,
                )
            win_name = f"NANNYCARE ROI Berceau — {cid} (1280x720)"
            sel = cv2.selectROI(win_name, disp_bgr, fromCenter=False, showCrosshair=True)
            cv2.destroyWindow(win_name)
            x, y, w, h = [int(v) for v in sel]
            if w <= 16 or h <= 16:
                if prev_box is not None:
                    box = list(prev_box)
                    print(f"  {cid}: reutilisation de la boite precedente -> {box}")
                else:
                    raise RuntimeError(f"Aucune boite tracee pour {cid} (operation annulee)")
            else:
                box = [x, y, w, h]
                print(f"  {cid}: boite enregistree (1280x720) -> {box}")
            roi_map[cid] = box
            prev_box = box

    # Enregistrer dans configs/demo5min.yaml
    _update_yaml_roi_berceau(cfg_path, roi_map)

    # Superposition des 5 boites + mesure de stabilite camera entre les 5 segments
    REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    base_id = clips[0]["id"]
    overlay = first_frames_rgb[base_id].copy()
    palette = [
        (110, 231, 183),
        (244, 143, 177),
        (197, 163, 255),
        (252, 211, 77),
        (96, 165, 250),
    ]
    ious_vs_first: dict[str, float] = {}
    border_mad_vs_first: dict[str, float] = {}
    f0 = first_frames_rgb[base_id].astype(np.float32)
    # Bordures exterieures (10 % gauche/droite) pour mesurer si la camera a bouge independamment du bebe
    b_mask = np.zeros((dst_h, dst_w), dtype=bool)
    b_mask[:, :int(0.12 * dst_w)] = True
    b_mask[:, int(0.88 * dst_w):] = True

    for i, cl in enumerate(clips):
        cid = cl["id"]
        x, y, w, h = roi_map[cid]
        col = palette[i % len(palette)]
        cv2.rectangle(overlay, (x, y), (x + w, y + h), col, 2)
        cv2.putText(
            overlay, f"{cid}: [{x},{y},{w},{h}]",
            (18, 34 + i * 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, col, 2, cv2.LINE_AA,
        )
        ious_vs_first[cid] = round(_box_iou_xywh(roi_map[base_id], roi_map[cid]), 4)
        fi = first_frames_rgb[cid].astype(np.float32)
        border_mad_vs_first[cid] = round(float(np.mean(np.abs(fi[b_mask] - f0[b_mask]))), 2)

    min_iou = min(ious_vs_first.values())
    max_border_mad = max(border_mad_vs_first.values())
    camera_fixed_confirmed = bool(min_iou >= 0.85 and max_border_mad <= 10.0)

    overlay_path = REVIEW_DIR / "crib_boxes_overlay.jpg"
    cv2.imwrite(str(overlay_path), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 88])

    check_out = {
        "config_updated": str(cfg_path.relative_to(ROOT)).replace("\\", "/"),
        "roi_berceau_1280x720": roi_map,
        "iou_vs_clip_001": ious_vs_first,
        "min_box_iou": min_iou,
        "border_mad_vs_clip_001": border_mad_vs_first,
        "max_border_mad": max_border_mad,
        "camera_fixed_confirmed": camera_fixed_confirmed,
        "overlay_image": str(overlay_path.relative_to(ROOT)).replace("\\", "/"),
    }
    check_path = REVIEW_DIR / "crib_boxes_check.json"
    check_path.write_text(json.dumps(check_out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== Confirmation stabilite camera & superposition ===")
    print(json.dumps(check_out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
