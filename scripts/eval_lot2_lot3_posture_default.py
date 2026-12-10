"""Lots 2 & 3 — Evaluation UNIQUE sur SyRIP validate100 de la configuration par defaut du pipeline :
`mobile_fidip.pth`, `flip_test=False`, `full_frame` (`bbox_xywh=None`), garde-fou de presence actif.

Strictement AUCUN reglage de seuil sur validate100 : le garde-fou (`MOBILE_PRESENCE_GUARD`)
a ete calibre uniquement sur SyRIP train600 + 4 categories de negatifs puis gele avant ce script.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import cv2
import numpy as np
import torch
from sklearn.metrics import confusion_matrix

from eval_step1_posture import (
    TRAIN600_ANNO,
    VAL100_ANNO,
    VAL100_IMG_DIR,
    _clean_bbox,
    _coco_eval_keypoints,
    _compute_pck,
)
from nannycare.models.posture_fidip import (
    CHECKPOINT_TO_NANNYCARE_MAP,
    MOBILE_PRESENCE_GUARD,
    POSTURE_CHECKPOINT_CLASSES,
    FiDIPPoseEstimator,
    InfantPostureClassifier,
)


def make_negative_categories() -> dict[str, list[np.ndarray]]:
    """Genere les 4 categories de negatifs (synthetiques + recadrages arriere-plan AIR sans bebe)."""
    # 1. Berceau vide synthetique (50 images)
    rng1 = np.random.default_rng(101)
    cribs = []
    for i in range(50):
        h, w = int(rng1.choice([360, 480, 720])), int(rng1.choice([480, 640, 960]))
        base = int(rng1.integers(140, 235))
        img = np.full((h, w, 3), base, dtype=np.uint8)
        yy = np.linspace(-1, 1, h)[:, None]
        shade = (15.0 * np.sin(2 * np.pi * (rng1.uniform(0.5, 2.0) * yy + rng1.uniform(0.0, 1.0)))).astype(np.int16)
        img = np.clip(img.astype(np.int16) + shade[:, :, None], 0, 255).astype(np.uint8)
        bar_col = [int(rng1.integers(30, 160))] * 3 if i % 2 == 0 else [
            int(rng1.integers(110, 190)), int(rng1.integers(80, 150)), int(rng1.integers(50, 110))
        ]
        spacing = int(rng1.integers(32, 85))
        thick = int(rng1.integers(6, 18))
        if i % 3 != 2:
            for x in range(int(rng1.integers(0, spacing)), w, spacing):
                cv2.rectangle(img, (x, 0), (min(w - 1, x + thick), h), bar_col, -1)
        else:
            for y in range(int(rng1.integers(0, spacing)), h, spacing):
                cv2.rectangle(img, (0, y), (w, min(h - 1, y + thick)), bar_col, -1)
        cv2.rectangle(img, (0, 0), (w, int(0.08 * h)), bar_col, -1)
        cv2.rectangle(img, (0, int(0.88 * h)), (w, h), bar_col, -1)
        noise = rng1.normal(0, rng1.uniform(2.0, 8.0), size=img.shape)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        if i % 2 == 0:
            g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            img = np.stack([g, g, g], axis=-1)
        cribs.append(img)

    # 2. Bruit synthetique (50 images)
    rng2 = np.random.default_rng(202)
    noises = []
    for i in range(50):
        h, w = 480, 640
        mode = i % 4
        if mode == 0:
            img = rng2.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
        elif mode == 1:
            g = rng2.integers(0, 256, size=(h, w), dtype=np.uint8)
            img = np.stack([g, g, g], axis=-1)
        elif mode == 2:
            img = np.clip(rng2.normal(128, rng2.uniform(25, 70), size=(h, w, 3)), 0, 255).astype(np.uint8)
        else:
            low = rng2.integers(0, 256, size=(h // 4, w // 4, 3), dtype=np.uint8)
            img = cv2.resize(low, (w, h), interpolation=cv2.INTER_NEAREST)
        noises.append(img)

    # 3. Textures geometriques / plis synthetiques (50 images)
    rng3 = np.random.default_rng(303)
    textures = []
    for i in range(50):
        h, w = 480, 640
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        mode = i % 5
        if mode == 0:
            sz = int(rng3.integers(12, 64))
            pat = (((xx // sz).astype(int) + (yy // sz).astype(int)) % 2) * 200 + 28
            img = np.stack([pat, pat, pat], axis=-1).astype(np.uint8)
        elif mode == 1:
            fx, fy = rng3.uniform(0.01, 0.06), rng3.uniform(0.01, 0.06)
            ph = rng3.uniform(0, 6.28)
            val = 128 + 60 * np.sin(xx * fx + yy * fy + ph) + 30 * np.cos(xx * fx * 1.7 - yy * fy * 0.8)
            img = np.clip(val, 0, 255).astype(np.uint8)
            img = np.stack([img, img, img], axis=-1)
        elif mode == 2:
            img = np.full((h, w, 3), int(rng3.integers(160, 240)), dtype=np.uint8)
            for _ in range(int(rng3.integers(8, 25))):
                col = [int(c) for c in rng3.integers(20, 220, size=3)]
                cx, cy = int(rng3.integers(0, w)), int(rng3.integers(0, h))
                r = int(rng3.integers(15, 70))
                if rng3.random() < 0.5:
                    cv2.circle(img, (cx, cy), r, col, -1)
                else:
                    cv2.rectangle(img, (cx - r, cy - r), (cx + r, cy + r), col, -1)
        elif mode == 3:
            lo = rng3.normal(150, 50, size=(h // 8, w // 8, 3)).astype(np.float32)
            img = np.clip(cv2.resize(lo, (w, h), interpolation=cv2.INTER_CUBIC), 0, 255).astype(np.uint8)
            img = np.clip(img.astype(np.float32) + rng3.normal(0, 6, size=img.shape), 0, 255).astype(np.uint8)
        else:
            k = rng3.uniform(0.04, 0.18)
            val = 128 + 90 * np.sin(k * (xx + yy))
            c1 = np.clip(val, 0, 255).astype(np.uint8)
            c2 = np.clip(255 - val * 0.6, 0, 255).astype(np.uint8)
            img = np.stack([c1, c2, c1], axis=-1)
        textures.append(img)

    # 4. Zones d'arriere-plan sans bebe recadrees dans les frames AIR (verifiees hors bbox personne yolov8m)
    from ultralytics import YOLO

    rng4 = np.random.default_rng(404)
    det = YOLO(str(ROOT / "third_party/air-400/roi_detectors/yolov8m.pt"))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    air_videos = sorted(list((ROOT / "data/air_raw").rglob("*.mp4")))
    step = max(1, len(air_videos) // 40)
    air_bg = []
    for vp in air_videos[::step]:
        if len(air_bg) >= 50:
            break
        cap = cv2.VideoCapture(str(vp))
        ok, frame_bgr = cap.read()
        cap.release()
        if not ok or frame_bgr is None:
            continue
        h, w = frame_bgr.shape[:2]
        res = det.predict(frame_bgr, device=dev, verbose=False, conf=0.10, classes=[0])[0]
        pboxes = []
        if res.boxes is not None and len(res.boxes) > 0:
            for b in res.boxes.xyxy.cpu().numpy():
                bw, bh = b[2] - b[0], b[3] - b[1]
                pboxes.append((b[0] - 0.15 * bw, b[1] - 0.15 * bh, b[2] + 0.15 * bw, b[3] + 0.15 * bh))
        if not pboxes:
            continue
        cs = max(160, min(360, int(0.32 * min(h, w))))
        cands = [
            (0, 0, cs, cs), (w - cs, 0, w, cs), (0, h - cs, cs, h), (w - cs, h - cs, w, h),
            (w // 2 - cs // 2, 0, w // 2 + cs // 2, cs), (w // 2 - cs // 2, h - cs, w // 2 + cs // 2, h),
        ]
        rng4.shuffle(cands)
        for x1, y1, x2, y2 in cands:
            if len(air_bg) >= 50:
                break
            if any(min(x2, px2) > max(x1, px1) and min(y2, py2) > max(y1, py1) for px1, py1, px2, py2 in pboxes):
                continue
            crop_bgr = frame_bgr[y1:y2, x1:x2]
            gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
            if float(np.std(gray)) < 5.0 or float(cv2.Laplacian(gray, cv2.CV_64F).var()) < 15.0:
                continue
            air_bg.append(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))

    return {
        "berceau_vide_synthetique": cribs,
        "bruit_synthetique": noises,
        "textures_geometriques": textures,
        "arriere_plan_air_sans_bebe": air_bg,
    }


def eval_config_on_val100(
    est: FiDIPPoseEstimator,
    clf: InfantPostureClassifier,
    gt_records: list[dict[str, Any]],
    use_gt_bbox: bool,
) -> dict[str, Any]:
    coco_res = []
    preds_xy: dict[int, np.ndarray] = {}
    y_true, y_pred_all = [], []
    n_valid = 0
    reject_reasons: Counter[str] = Counter()

    for rec in gt_records:
        bbox = rec["clean_bbox"] if use_gt_bbox else None
        p_out = est.predict(rec["image_rgb"], bbox_xywh=bbox)
        k_xy, k_sc = p_out["keypoints_xy"], p_out["scores"]
        preds_xy[rec["image_id"]] = k_xy
        flat = []
        for j in range(17):
            flat.extend([float(k_xy[j, 0]), float(k_xy[j, 1]), float(k_sc[j])])
        coco_res.append({
            "image_id": int(rec["image_id"]),
            "category_id": 1,
            "keypoints": flat,
            "score": float(np.mean(k_sc)) if p_out["valid"] else 0.0,
        })

        gt_cls = rec["posture"]
        y_true.append(POSTURE_CHECKPOINT_CLASSES.index(gt_cls))
        if p_out["valid"]:
            clf_out = clf.predict(k_xy, k_sc, min_valid_body_kpts=6)
            if clf_out["valid"] and clf_out["classe_checkpoint"] is not None:
                n_valid += 1
                y_pred_all.append(POSTURE_CHECKPOINT_CLASSES.index(clf_out["classe_checkpoint"]))
            else:
                reject_reasons[str(clf_out.get("reason", "clf_invalid"))] += 1
                y_pred_all.append(-1)
        else:
            reject_reasons[str(p_out.get("reason", "pose_invalid"))] += 1
            y_pred_all.append(-1)

    coco_m = _coco_eval_keypoints(VAL100_ANNO, coco_res)
    pck_m = _compute_pck(preds_xy, gt_records)

    valid_mask = [p >= 0 for p in y_pred_all]
    yt_v = [t for t, m in zip(y_true, valid_mask) if m]
    yp_v = [p for p, m in zip(y_pred_all, valid_mask) if m]
    cm_valid = confusion_matrix(yt_v, yp_v, labels=[0, 1, 2, 3]) if yt_v else np.zeros((4, 4), dtype=int)

    per_class = {}
    for idx, cname in enumerate(POSTURE_CHECKPOINT_CLASSES):
        supp = sum(1 for t in y_true if t == idx)
        supp_valid = sum(1 for t, m in zip(y_true, valid_mask) if t == idx and m)
        tp = sum(1 for t, p in zip(y_true, y_pred_all) if t == idx and p == idx)
        per_class[cname] = {
            "mapped_nannycare": CHECKPOINT_TO_NANNYCARE_MAP[cname],
            "support_total": int(supp),
            "support_valid": int(supp_valid),
            "tp": int(tp),
            "recall_end_to_end_all100": round(float(tp / max(supp, 1)), 4),
            "recall_on_valid_only": round(float(tp / max(supp_valid, 1)), 4) if supp_valid else 0.0,
        }

    total = len(y_true)
    correct = sum(1 for t, p in zip(y_true, y_pred_all) if t == p)
    return {
        "n_samples": int(total),
        "n_valid": int(n_valid),
        "valid_rate": round(float(n_valid / max(total, 1)), 4),
        "reject_reasons": dict(reject_reasons),
        "pose_coco_oks": {k: round(float(v), 4) for k, v in coco_m.items()},
        "pose_pck": {k: round(float(v), 4) if isinstance(v, float) else v for k, v in pck_m.items()},
        "posture_accuracy_end_to_end_all100": round(float(correct / max(total, 1)), 4),
        "posture_accuracy_on_valid_only": round(float(correct / max(n_valid, 1)), 4) if n_valid else 0.0,
        "prone_ventre_recall_end_to_end_all100": per_class["Prone"]["recall_end_to_end_all100"],
        "prone_ventre_recall_on_valid_only": per_class["Prone"]["recall_on_valid_only"],
        "per_class": per_class,
        "confusion_matrix_valid_labels": list(POSTURE_CHECKPOINT_CLASSES),
        "confusion_matrix_valid_only": cm_valid.tolist(),
    }


def main() -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    val_data = json.load(open(VAL100_ANNO, encoding="utf-8"))
    tr_data = json.load(open(TRAIN600_ANNO, encoding="utf-8"))
    overlap = {x["file_name"] for x in val_data["images"]} & {x["file_name"] for x in tr_data["images"]}
    assert len(overlap) == 0

    ann_by_img = {a["image_id"]: a for a in val_data["annotations"]}
    gt_records = []
    for img_info in val_data["images"]:
        img_id = int(img_info["id"])
        ann = ann_by_img[img_id]
        bgr = cv2.imread(str(VAL100_IMG_DIR / img_info["file_name"]))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        gt_records.append({
            "image_id": img_id,
            "file_name": img_info["file_name"],
            "posture": img_info.get("posture"),
            "clean_bbox": _clean_bbox(ann["bbox"], rgb.shape[1], rgb.shape[0]),
            "gt_kpts": np.asarray(ann["keypoints"], dtype=np.float32).reshape(17, 3),
            "image_rgb": rgb,
        })

    clf = InfantPostureClassifier(device=dev)

    # 1. Configuration EXACTE par defaut du pipeline : mobile_fidip, flip_test=False, full_frame, garde-fou ACTIF
    est_def_guard = FiDIPPoseEstimator(variant="mobile", device=dev, flip_test=False, enable_presence_guard=True)
    res_def_guard = eval_config_on_val100(est_def_guard, clf, gt_records, use_gt_bbox=False)

    # 2. Ablation SANS garde-fou (flip_test=False, full_frame) pour mesurer exactement l'impact du garde-fou
    est_def_noguard = FiDIPPoseEstimator(variant="mobile", device=dev, flip_test=False, enable_presence_guard=False)
    res_def_noguard = eval_config_on_val100(est_def_noguard, clf, gt_records, use_gt_bbox=False)

    # 3. Evaluation des faux positifs sur les 4 categories de negatifs (avec vs sans garde-fou)
    neg_cats = make_negative_categories()
    neg_report = {}
    tot_n, tot_fp_guard, tot_fp_noguard = 0, 0, 0
    for cname, imgs in neg_cats.items():
        fp_g = sum(1 for im in imgs if est_def_guard.predict(im, bbox_xywh=None)["valid"])
        fp_ng = sum(1 for im in imgs if est_def_noguard.predict(im, bbox_xywh=None)["valid"])
        tot_n += len(imgs)
        tot_fp_guard += fp_g
        tot_fp_noguard += fp_ng
        neg_report[cname] = {
            "n_images": int(len(imgs)),
            "fp_before_guard": int(fp_ng),
            "fpr_before_guard": round(float(fp_ng / max(len(imgs), 1)), 4),
            "fp_after_guard": int(fp_g),
            "fpr_after_guard": round(float(fp_g / max(len(imgs), 1)), 4),
        }

    payload = {
        "protocol_note": (
            "Garde-fou de presence calibre UNIQUEMENT sur SyRIP train600 (600 images) + 187 negatifs, "
            "puis gele et evalue UNE SEULE FOIS sur SyRIP validate100 (0 chevauchement avec train600)."
        ),
        "presence_guard_thresholds": MOBILE_PRESENCE_GUARD,
        "posture_checkpoint_caveat": (
            "RESERVE MAJEURE (C2) : kpts_ckpt.pth contient {'epoch': 399, 'acc': 87.0}, soit exactement "
            "l'accuracy obtenue sur validate100 en keypoints GT (87,0 %). La precision de classification "
            "de posture sur validate100 est donc OPTIMISTE et NON INDEPENDANTE."
        ),
        "default_pipeline_config_with_guard": {
            "description": "mobile_fidip.pth, flip_test=False, full_frame (bbox=None), garde-fou de presence ACTIF",
            **res_def_guard,
        },
        "default_pipeline_config_without_guard_ablation": {
            "description": "mobile_fidip.pth, flip_test=False, full_frame (bbox=None), SANS garde-fou (ablation)",
            **res_def_noguard,
        },
        "negatives_false_positive_evaluation": {
            "note": (
                "Ces negatifs sont synthetiques (berceau vide, bruit, textures) ou limites (recadrages "
                "d'arriere-plan AIR sans bebe) ; la precision reelle en berceau vide en conditions reelles reste INCONNUE."
            ),
            "total_negatives": int(tot_n),
            "total_fp_before_guard": int(tot_fp_noguard),
            "total_fpr_before_guard": round(float(tot_fp_noguard / max(tot_n, 1)), 4),
            "total_fp_after_guard": int(tot_fp_guard),
            "total_fpr_after_guard": round(float(tot_fp_guard / max(tot_n, 1)), 4),
            "by_category": neg_report,
        },
    }

    out_path = ROOT / "artifacts_air/metrics/lot2_lot3_posture_default_val100.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
