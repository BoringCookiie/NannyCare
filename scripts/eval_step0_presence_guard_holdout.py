"""Etape 0 — Correctif de validite du garde-fou de presence (split strict calibration / evaluation).

- Reprend les memes 4 categories de negatifs (187 images), separees en 2 moities strictement disjointes :
  * berceau_vide_synthetique (50) -> 25 calib / 25 eval
  * bruit_synthetique (50)        -> 25 calib / 25 eval
  * textures_geometriques (50)    -> 25 calib / 25 eval
  * arriere_plan_air_sans_bebe    -> decoupe STRICTEMENT par dossier de sujet AIR (ex. AIR_125/S01, AIR_400/S05),
                                     jamais par image (intersection des dossiers sujets = 0).
- Calibre les seuils UNIQUEMENT sur SyRIP train600 (600 pos.) + moitie calibration des negatifs.
- Evalue UNE SEULE FOIS sur la moitie reservee des negatifs (taux FP hors-echantillon par categorie).
- Compare les seuils retenus a `MOBILE_PRESENCE_GUARD` actuel ; si changement, re-evalue UNE FOIS validate100.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import cv2
import numpy as np
import torch

from eval_step1_posture import TRAIN600_ANNO
from nannycare.models.posture_fidip import (
    COCO_BODY_BONES,
    MOBILE_PRESENCE_GUARD,
    FiDIPPoseEstimator,
)

TRAIN600_IMG_DIR = ROOT / "data/syrip/SyRIP_Posture/SyRIP_Posture/images/train600"


def generate_negatives_with_meta() -> dict[str, list[dict]]:
    """Genere exactement les memes 187 negatifs qu'en Lot 2, avec metadata de dossier sujet AIR."""
    # 1. Berceau vide synthetique (50)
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
        cribs.append({"img": img, "group": f"synth_crib_{i:02d}"})

    # 2. Bruit synthetique (50)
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
        noises.append({"img": img, "group": f"synth_noise_{i:02d}"})

    # 3. Textures geometriques (50)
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
        textures.append({"img": img, "group": f"synth_tex_{i:02d}"})

    # 4. Arriere-plans AIR sans bebe (avec dossier sujet AIR exact : ex. AIR_125/S01)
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
        # Identifier le dossier sujet exact : AIR_125/S01 ou AIR_400/S05
        rel = vp.relative_to(ROOT / "data/air_raw").parts
        subj_folder = f"{rel[0]}/{rel[1]}" if len(rel) >= 2 else rel[0]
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
            air_bg.append({"img": cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB), "group": subj_folder, "video": str(vp.relative_to(ROOT))})

    return {
        "berceau_vide_synthetique": cribs,
        "bruit_synthetique": noises,
        "textures_geometriques": textures,
        "arriere_plan_air_sans_bebe": air_bg,
    }


def split_air_by_subject_folder(items: list[dict]) -> tuple[list[dict], list[dict], list[str], list[str]]:
    """Decoupe les recadrages AIR STRICTEMENT par dossier de sujet (jamais par image) en 2 moities equilibrees."""
    by_subj: dict[str, list[dict]] = defaultdict(list)
    for it in items:
        by_subj[it["group"]].append(it)
    # Tri deterministe par taille decroissante puis nom de dossier -> affectation alternee equilibree
    ordered = sorted(by_subj.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    cal_items, ev_items = [], []
    cal_subjs, ev_subjs = [], []
    for subj, sub_list in ordered:
        if len(cal_items) <= len(ev_items):
            cal_items.extend(sub_list)
            cal_subjs.append(subj)
        else:
            ev_items.extend(sub_list)
            ev_subjs.append(subj)
    assert len(set(cal_subjs) & set(ev_subjs)) == 0
    return cal_items, ev_items, sorted(cal_subjs), sorted(ev_subjs)


def extract_stats(est: FiDIPPoseEstimator, img_rgb: np.ndarray) -> dict[str, float]:
    out = est.predict(img_rgb, bbox_xywh=None)
    if out["reason"] == "empty_or_blurry_image":
        return {"blur": 1.0, "mean_all": 0.0, "med_bone": 99.0, "n_ib_12": 0, "n_ib_15": 0, "n_ib_18": 0, "n_ib_20": 0}
    kxy, sc = out["keypoints_xy"], out["scores"]
    h, w = img_rgb.shape[:2]
    diag = float(np.hypot(w, h))
    in_b = (kxy[:, 0] >= 0.0) & (kxy[:, 0] < float(w)) & (kxy[:, 1] >= 0.0) & (kxy[:, 1] < float(h))
    bone_lens = [float(np.linalg.norm(kxy[a] - kxy[b]) / max(diag, 1e-6)) for a, b in COCO_BODY_BONES]
    return {
        "blur": 0.0,
        "mean_all": float(np.mean(sc)),
        "med_bone": float(np.median(bone_lens)),
        "n_ib_12": int(np.sum(in_b & (sc >= 0.12))),
        "n_ib_15": int(np.sum(in_b & (sc >= 0.15))),
        "n_ib_18": int(np.sum(in_b & (sc >= 0.18))),
        "n_ib_20": int(np.sum(in_b & (sc >= 0.20))),
    }


def apply_rule(f: dict[str, float], m_min: float, p_key: str, k_min: int, mb_max: float) -> bool:
    return (
        (not f["blur"])
        and f["mean_all"] >= m_min
        and f[p_key] >= k_min
        and 0.03 <= f["med_bone"] <= mb_max
    )


def main() -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    est_raw = FiDIPPoseEstimator(variant="mobile", device=dev, flip_test=False, enable_presence_guard=False)

    # 1. Positives : SyRIP train600 UNIQUEMENT (zero acces a validate100)
    tr_data = json.load(open(TRAIN600_ANNO, encoding="utf-8"))
    pos_feats = []
    for img_info in tr_data["images"]:
        bgr = cv2.imread(str(TRAIN600_IMG_DIR / img_info["file_name"]))
        if bgr is not None:
            pos_feats.append(extract_stats(est_raw, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))

    # 2. Negatives : split strict 50/50 (par dossier sujet pour AIR)
    neg_meta = generate_negatives_with_meta()
    cal_neg_by_cat: dict[str, list[dict]] = {}
    eval_neg_by_cat: dict[str, list[dict]] = {}

    for cname in ("berceau_vide_synthetique", "bruit_synthetique", "textures_geometriques"):
        items = neg_meta[cname]
        mid = len(items) // 2
        cal_neg_by_cat[cname] = items[:mid]
        eval_neg_by_cat[cname] = items[mid:]

    air_cal, air_eval, air_cal_subjs, air_eval_subjs = split_air_by_subject_folder(
        neg_meta["arriere_plan_air_sans_bebe"]
    )
    cal_neg_by_cat["arriere_plan_air_sans_bebe"] = air_cal
    eval_neg_by_cat["arriere_plan_air_sans_bebe"] = air_eval

    cal_feats_by_cat = {c: [extract_stats(est_raw, it["img"]) for it in lst] for c, lst in cal_neg_by_cat.items()}
    eval_feats_by_cat = {c: [extract_stats(est_raw, it["img"]) for it in lst] for c, lst in eval_neg_by_cat.items()}
    cal_all = [f for fs in cal_feats_by_cat.values() for f in fs]
    eval_all = [f for fs in eval_feats_by_cat.values() for f in fs]

    # 3. Calibration UNIQUEMENT sur train600 + moitie calibration des negatifs
    best = None
    for p_key, p_val in (("n_ib_12", 0.12), ("n_ib_15", 0.15), ("n_ib_18", 0.18), ("n_ib_20", 0.20)):
        for k_min in (5, 6, 7, 8, 9, 10):
            for m_min in (0.12, 0.14, 0.15, 0.16):
                for mb_max in (0.25, 0.30, 0.35, 0.40, 0.45):
                    tpr = float(np.mean([apply_rule(f, m_min, p_key, k_min, mb_max) for f in pos_feats]))
                    fpr = float(np.mean([apply_rule(f, m_min, p_key, k_min, mb_max) for f in cal_all]))
                    bal = 0.5 * (tpr + (1.0 - fpr))
                    cand = (bal, -fpr, tpr, m_min, p_val, p_key, k_min, mb_max)
                    if best is None or cand > best:
                        best = cand

    assert best is not None
    bal_cal, nfpr_cal, tpr_cal, m_min, p_val, p_key, k_min, mb_max = best
    new_thresholds = {
        "min_mean_score": m_min,
        "min_kpt_peak_score": p_val,
        "min_in_bounds_strong_kpts": k_min,
        "min_med_bone_rel": 0.03,
        "max_med_bone_rel": mb_max,
    }
    thresholds_changed = (new_thresholds != MOBILE_PRESENCE_GUARD)

    # 4. Evaluation UNIQUE sur la moitie reservee des negatifs (hors-echantillon)
    def eval_split(feats_by_cat: dict[str, list[dict[str, float]]]) -> dict:
        by_cat = {}
        tot_n, tot_fp = 0, 0
        for cname, fs in feats_by_cat.items():
            fp = sum(1 for f in fs if apply_rule(f, m_min, p_key, k_min, mb_max))
            tot_n += len(fs)
            tot_fp += fp
            by_cat[cname] = {
                "n_images": len(fs),
                "fp": int(fp),
                "fpr": round(float(fp / max(len(fs), 1)), 4),
            }
        return {
            "total_images": int(tot_n),
            "total_fp": int(tot_fp),
            "total_fpr": round(float(tot_fp / max(tot_n, 1)), 4),
            "by_category": by_cat,
        }

    # Also evaluate current MOBILE_PRESENCE_GUARD directly on held-out half for exact comparison
    curr_p_key = f"n_ib_{int(round(MOBILE_PRESENCE_GUARD['min_kpt_peak_score']*100))}"
    curr_eval_by_cat = {}
    curr_tot_n, curr_tot_fp = 0, 0
    for cname, fs in eval_feats_by_cat.items():
        fp = sum(
            1 for f in fs
            if apply_rule(
                f,
                MOBILE_PRESENCE_GUARD["min_mean_score"],
                curr_p_key,
                MOBILE_PRESENCE_GUARD["min_in_bounds_strong_kpts"],
                MOBILE_PRESENCE_GUARD["max_med_bone_rel"],
            )
        )
        curr_tot_n += len(fs)
        curr_tot_fp += fp
        curr_eval_by_cat[cname] = {"n_images": len(fs), "fp": int(fp), "fpr": round(float(fp / max(len(fs), 1)), 4)}

    report = {
        "split_protocol": {
            "positives_calibration": "SyRIP train600 (600 images, 0 chevauchement validate100)",
            "negatives_split": "50/50 strictement disjoint par categorie ; recadrages AIR decoupes STRICTEMENT par dossier de sujet (jamais par image)",
            "air_calibration_subject_folders": air_cal_subjs,
            "air_evaluation_subject_folders": air_eval_subjs,
            "air_subject_folder_overlap": len(set(air_cal_subjs) & set(air_eval_subjs)),
            "n_negatives_calibration": len(cal_all),
            "n_negatives_evaluation_heldout": len(eval_all),
        },
        "previous_thresholds_in_sample_187": MOBILE_PRESENCE_GUARD,
        "calibrated_thresholds_on_half": new_thresholds,
        "thresholds_changed": thresholds_changed,
        "calibration_half_metrics": {
            "balanced_accuracy": round(bal_cal, 4),
            "tpr_train600": round(tpr_cal, 4),
            **eval_split(cal_feats_by_cat),
        },
        "heldout_evaluation_half_metrics": eval_split(eval_feats_by_cat),
        "current_thresholds_on_heldout_half": {
            "total_images": int(curr_tot_n),
            "total_fp": int(curr_tot_fp),
            "total_fpr": round(float(curr_tot_fp / max(curr_tot_n, 1)), 4),
            "by_category": curr_eval_by_cat,
        },
        "note": (
            "Ces negatifs restent synthetiques ou limites (recadrages d'arriere-plan AIR) ; "
            "la precision reelle en berceau vide en conditions reelles reste INCONNUE."
        ),
    }

    out_path = ROOT / "artifacts_air/metrics/step0_presence_guard_holdout.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
