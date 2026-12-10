"""Evaluation Etape 1 : Pose 2D (FiDIP HRNet/MobileNet + comparaison YOLO11n-Pose)
et Classification de posture 2D (`kpts_ckpt.pth`) UNIQUEMENT sur SyRIP validate100 (100 images).

Strictement interdit d'evaluer sur train600.
"""
from __future__ import annotations

import contextlib
import io
import json
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from nannycare.models.posture_fidip import (
    CHECKPOINT_TO_NANNYCARE_MAP,
    MISSING_TARGET_POSTURE_CLASSES,
    POSTURE_CHECKPOINT_CLASSES,
    FiDIPPoseEstimator,
    InfantPostureClassifier,
)

VAL100_ANNO = ROOT / "data/syrip/SyRIP_Posture/SyRIP_Posture/annotations/validate100/person_keypoints_validate_infant.json"
TRAIN600_ANNO = ROOT / "data/syrip/SyRIP_Posture/SyRIP_Posture/annotations/train600/person_keypoints_train_infant.json"
VAL100_IMG_DIR = ROOT / "data/syrip/SyRIP_Posture/SyRIP_Posture/images/validate100"
YOLO_WEIGHTS_DEST = ROOT / "third_party/weights/yolo11n-pose.pt"
OUT_JSON = ROOT / "artifacts_air/metrics/step1_posture_syrip_val100.json"


def _clean_bbox(bbox: list[float], w_img: int, h_img: int) -> list[float]:
    x, y, w, h = bbox[:4]
    x1 = max(0.0, float(x))
    y1 = max(0.0, float(y))
    x2 = min(float(w_img - 1), x1 + max(0.0, float(w) - 1.0))
    y2 = min(float(h_img - 1), y1 + max(0.0, float(h) - 1.0))
    return [x1, y1, max(1.0, x2 - x1 + 1.0), max(1.0, y2 - y1 + 1.0)]


def _coco_eval_keypoints(gt_json_path: Path, results: list[dict[str, Any]]) -> dict[str, float]:
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO(str(gt_json_path))
        coco_dt = coco_gt.loadRes(results)
        coco_eval = COCOeval(coco_gt, coco_dt, "keypoints")
        coco_eval.params.useSegm = None
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()
    s = coco_eval.stats
    return {
        "AP": float(s[0]),
        "AP50": float(s[1]),
        "AP75": float(s[2]),
        "AP_medium": float(s[3]),
        "AP_large": float(s[4]),
        "AR": float(s[5]),
        "AR50": float(s[6]),
        "AR75": float(s[7]),
    }


def _compute_pck(
    preds_xy: dict[int, np.ndarray],
    gt_records: list[dict[str, Any]],
) -> dict[str, float]:
    """PCK@0.05 et PCK@0.20 normalises par diagonale bbox GT + PCK@0.20 normalise par torse (epaule-hanche)."""
    hits_diag_005, hits_diag_020, total_kpts = 0, 0, 0
    hits_torso_020, total_torso_kpts = 0, 0
    for rec in gt_records:
        img_id = rec["image_id"]
        gt_k = rec["gt_kpts"]  # (17, 3)
        pr_k = preds_xy[img_id]  # (17, 2)
        _, _, bw, bh = rec["clean_bbox"]
        diag = float(np.hypot(bw, bh))
        vis = gt_k[:, 2] > 0
        if diag > 1e-6 and np.any(vis):
            dists = np.linalg.norm(pr_k[vis] - gt_k[vis, :2], axis=1)
            hits_diag_005 += int(np.sum(dists <= 0.05 * diag))
            hits_diag_020 += int(np.sum(dists <= 0.20 * diag))
            total_kpts += int(np.sum(vis))
        # Torso length: distance moyenne entre (left_shoulder=5, right_hip=12) et (right_shoulder=6, left_hip=11)
        torso_lens = []
        for a, b in ((5, 12), (6, 11)):
            if gt_k[a, 2] > 0 and gt_k[b, 2] > 0:
                torso_lens.append(float(np.linalg.norm(gt_k[a, :2] - gt_k[b, :2])))
        if torso_lens and np.any(vis):
            tlen = float(np.mean(torso_lens))
            if tlen > 1e-6:
                dists = np.linalg.norm(pr_k[vis] - gt_k[vis, :2], axis=1)
                hits_torso_020 += int(np.sum(dists <= 0.20 * tlen))
                total_torso_kpts += int(np.sum(vis))
    return {
        "PCK@0.05_bbox_diag": float(hits_diag_005 / max(total_kpts, 1)),
        "PCK@0.20_bbox_diag": float(hits_diag_020 / max(total_kpts, 1)),
        "PCK@0.20_torso": float(hits_torso_020 / max(total_torso_kpts, 1)),
        "n_visible_kpts": int(total_kpts),
    }


def _benchmark_fn(fn, warmup: int = 5, runs: int = 30, sync_cuda: bool = False) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    if sync_cuda and torch.cuda.is_available():
        torch.cuda.synchronize()
    times_ms = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        if sync_cuda and torch.cuda.is_available():
            torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        "mean_ms": float(np.mean(arr)),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "runs": int(runs),
    }


def _eval_posture_on_kpts(
    clf: InfantPostureClassifier,
    gt_records: list[dict[str, Any]],
    kpts_by_id: dict[int, tuple[np.ndarray, np.ndarray]],
) -> dict[str, Any]:
    y_true, y_pred = [], []
    n_invalid = 0
    for rec in gt_records:
        img_id = rec["image_id"]
        gt_cls = rec["posture"]
        if gt_cls not in POSTURE_CHECKPOINT_CLASSES:
            continue
        kxy, ksc = kpts_by_id[img_id]
        res = clf.predict(kxy, ksc, min_valid_body_kpts=1)
        y_true.append(POSTURE_CHECKPOINT_CLASSES.index(gt_cls))
        if not res["valid"] or res["classe_checkpoint"] is None:
            n_invalid += 1
            y_pred.append(-1)
        else:
            y_pred.append(POSTURE_CHECKPOINT_CLASSES.index(res["classe_checkpoint"]))

    # Remplacer invalides par classe -1 hors matrice 4x4, tout en les comptant explicitement
    valid_mask = [p >= 0 for p in y_pred]
    yt_v = [t for t, m in zip(y_true, valid_mask) if m]
    yp_v = [p for p, m in zip(y_pred, valid_mask) if m]
    cm = confusion_matrix(yt_v, yp_v, labels=[0, 1, 2, 3])

    per_class = {}
    recalls = []
    for idx, cname in enumerate(POSTURE_CHECKPOINT_CLASSES):
        support = sum(1 for t in y_true if t == idx)
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == idx and p == idx)
        rec_val = float(tp / support) if support > 0 else float("nan")
        recalls.append(rec_val)
        per_class[cname] = {
            "mapped_nannycare": CHECKPOINT_TO_NANNYCARE_MAP[cname],
            "support": int(support),
            "tp": int(tp),
            "recall": rec_val,
        }
    total = len(y_true)
    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    return {
        "n_samples": int(total),
        "n_invalid_pose": int(n_invalid),
        "accuracy": float(correct / max(total, 1)),
        "macro_recall": float(np.nanmean(recalls)),
        "prone_ventre_recall": float(per_class["Prone"]["recall"]),
        "per_class": per_class,
        "confusion_matrix_labels": list(POSTURE_CHECKPOINT_CLASSES),
        "confusion_matrix": cm.tolist(),
    }


def _eval_yolo11n_pose(
    gt_records: list[dict[str, Any]],
    mode: str = "gt_crop",
) -> tuple[dict[str, Any], dict[int, tuple[np.ndarray, np.ndarray]], dict[str, dict[str, float]]]:
    """Compare YOLO11n-Pose pre-entraine COCO (licence AGPL-3.0) sur validate100."""
    from ultralytics import YOLO

    if not YOLO_WEIGHTS_DEST.is_file():
        YOLO_WEIGHTS_DEST.parent.mkdir(parents=True, exist_ok=True)
        model_tmp = YOLO("yolo11n-pose.pt")
        src = Path(model_tmp.ckpt_path)
        if src.is_file() and src.resolve() != YOLO_WEIGHTS_DEST.resolve():
            shutil.copy2(src, YOLO_WEIGHTS_DEST)
            # Nettoyer copie racine si creee dans cwd
            root_copy = ROOT / "yolo11n-pose.pt"
            if root_copy.is_file():
                root_copy.unlink()

    device_gpu = "cuda" if torch.cuda.is_available() else "cpu"
    yolo_gpu = YOLO(str(YOLO_WEIGHTS_DEST))

    coco_results = []
    preds_xy: dict[int, np.ndarray] = {}
    kpts_by_id: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    n_detected = 0

    for rec in gt_records:
        img_rgb = rec["image_rgb"]
        img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        bx, by, bw, bh = rec["clean_bbox"]
        if mode == "gt_crop":
            x1 = max(0, int(np.floor(bx)))
            y1 = max(0, int(np.floor(by)))
            x2 = min(img_bgr.shape[1], int(np.ceil(bx + bw)))
            y2 = min(img_bgr.shape[0], int(np.ceil(by + bh)))
            inp_img = img_bgr[y1:y2, x1:x2]
            ox, oy = float(x1), float(y1)
        else:
            inp_img = img_bgr
            ox, oy = 0.0, 0.0

        res = yolo_gpu.predict(inp_img, device=device_gpu, verbose=False, conf=0.05)[0]
        if res.keypoints is not None and len(res.keypoints) > 0 and res.keypoints.xy.shape[0] > 0:
            # Choisir la detection avec meilleure confiance (ou meilleur IoU en mode full_image)
            best_i = 0
            if mode == "full_image" and res.boxes is not None and len(res.boxes) > 1:
                best_iou = -1.0
                for idx_b, b_xyxy in enumerate(res.boxes.xyxy.cpu().numpy()):
                    ix1 = max(bx, float(b_xyxy[0]))
                    iy1 = max(by, float(b_xyxy[1]))
                    ix2 = min(bx + bw, float(b_xyxy[2]))
                    iy2 = min(by + bh, float(b_xyxy[3]))
                    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                    area_b = max(0.0, float(b_xyxy[2] - b_xyxy[0])) * max(0.0, float(b_xyxy[3] - b_xyxy[1]))
                    iou = inter / max(bw * bh + area_b - inter, 1e-6)
                    if iou > best_iou:
                        best_iou = iou
                        best_i = idx_b
            k_xy = res.keypoints.xy[best_i].cpu().numpy().astype(np.float32)
            k_xy[:, 0] += ox
            k_xy[:, 1] += oy
            k_sc = (
                res.keypoints.conf[best_i].cpu().numpy().astype(np.float32)
                if res.keypoints.conf is not None
                else np.ones((17,), dtype=np.float32)
            )
            det_score = float(res.boxes.conf[best_i].item()) if res.boxes is not None and len(res.boxes) > 0 else float(np.mean(k_sc))
            n_detected += 1
        else:
            k_xy = np.zeros((17, 2), dtype=np.float32)
            k_sc = np.zeros((17,), dtype=np.float32)
            det_score = 0.0

        preds_xy[rec["image_id"]] = k_xy
        kpts_by_id[rec["image_id"]] = (k_xy, k_sc)
        flat = []
        for j in range(17):
            flat.extend([float(k_xy[j, 0]), float(k_xy[j, 1]), float(k_sc[j])])
        coco_results.append({
            "image_id": int(rec["image_id"]),
            "category_id": 1,
            "keypoints": flat,
            "score": float(det_score),
        })

    coco_m = _coco_eval_keypoints(VAL100_ANNO, coco_results)
    pck_m = _compute_pck(preds_xy, gt_records)

    # Latence sur 1 image representative
    sample_bgr = cv2.cvtColor(gt_records[0]["image_rgb"], cv2.COLOR_RGB2BGR)
    if mode == "gt_crop":
        bx, by, bw, bh = gt_records[0]["clean_bbox"]
        sample_inp = sample_bgr[int(by):int(by + bh), int(bx):int(bx + bw)]
    else:
        sample_inp = sample_bgr

    lat = {}
    if torch.cuda.is_available():
        lat["gpu_rtx3060"] = _benchmark_fn(lambda: yolo_gpu.predict(sample_inp, device="cuda", verbose=False), sync_cuda=True)
    yolo_cpu = YOLO(str(YOLO_WEIGHTS_DEST))
    lat["cpu_dev"] = _benchmark_fn(lambda: yolo_cpu.predict(sample_inp, device="cpu", verbose=False), sync_cuda=False)

    return {
        "mode": mode,
        "n_detected_of_100": int(n_detected),
        "coco_oks": coco_m,
        "pck": pck_m,
    }, kpts_by_id, lat


def main() -> None:
    # 1. Verification stricte absence de chevauchement validate100 vs train600
    val_data = json.load(open(VAL100_ANNO, encoding="utf-8"))
    tr_data = json.load(open(TRAIN600_ANNO, encoding="utf-8"))
    val_names = {x["file_name"] for x in val_data["images"]}
    tr_names = {x["file_name"] for x in tr_data["images"]}
    overlap = val_names & tr_names
    assert len(overlap) == 0, f"Fuite detectee entre validate100 et train600 : {len(overlap)}"

    ann_by_img = {a["image_id"]: a for a in val_data["annotations"]}
    gt_records = []
    gt_kpts_by_id: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for img_info in val_data["images"]:
        img_id = int(img_info["id"])
        ann = ann_by_img[img_id]
        img_path = VAL100_IMG_DIR / img_info["file_name"]
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            raise FileNotFoundError(img_path)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        cbox = _clean_bbox(ann["bbox"], img_rgb.shape[1], img_rgb.shape[0])
        gt_k = np.asarray(ann["keypoints"], dtype=np.float32).reshape(17, 3)
        gt_records.append({
            "image_id": img_id,
            "file_name": img_info["file_name"],
            "posture": img_info.get("posture"),
            "clean_bbox": cbox,
            "gt_kpts": gt_k,
            "image_rgb": img_rgb,
        })
        gt_kpts_by_id[img_id] = (gt_k[:, :2].copy(), (gt_k[:, 2] > 0).astype(np.float32))

    posture_dist = dict(Counter(r["posture"] for r in gt_records))
    print(f"SyRIP validate100 charge : {len(gt_records)} images | overlap train600 = 0 | postures = {posture_dist}")

    pose_results: dict[str, Any] = {}
    posture_evals: dict[str, Any] = {}

    clf_gpu = InfantPostureClassifier(device="cuda" if torch.cuda.is_available() else "cpu")
    clf_cpu = InfantPostureClassifier(device="cpu")

    # Plafond GT keypoints 2D
    posture_evals["gt_2d_keypoints_ceiling"] = _eval_posture_on_kpts(clf_gpu, gt_records, gt_kpts_by_id)

    # 2. FiDIP HRNet & MobileNet
    sample_img = gt_records[0]["image_rgb"]
    sample_box = gt_records[0]["clean_bbox"]

    for variant in ("hrnet", "mobile"):
        print(f"\n=== Evaluation FiDIP ({variant}) sur SyRIP validate100 ===")
        est_gpu = FiDIPPoseEstimator(variant=variant, device="cuda" if torch.cuda.is_available() else "cpu", flip_test=True)
        coco_res = []
        preds_xy: dict[int, np.ndarray] = {}
        kpts_by_id: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for rec in gt_records:
            out = est_gpu.predict(rec["image_rgb"], bbox_xywh=rec["clean_bbox"])
            k_xy, k_sc = out["keypoints_xy"], out["scores"]
            preds_xy[rec["image_id"]] = k_xy
            kpts_by_id[rec["image_id"]] = (k_xy, k_sc)
            flat = []
            for j in range(17):
                flat.extend([float(k_xy[j, 0]), float(k_xy[j, 1]), float(k_sc[j])])
            coco_res.append({
                "image_id": int(rec["image_id"]),
                "category_id": 1,
                "keypoints": flat,
                "score": float(np.mean(k_sc)),
            })
        coco_m = _coco_eval_keypoints(VAL100_ANNO, coco_res)
        pck_m = _compute_pck(preds_xy, gt_records)

        # Latence CPU & GPU (avec flip_test=True comme evalue, + sans flip_test pour info temps reel)
        lat = {}
        if torch.cuda.is_available():
            lat["gpu_rtx3060_flip"] = _benchmark_fn(lambda: est_gpu.predict(sample_img, sample_box), sync_cuda=True)
            est_gpu_noflip = FiDIPPoseEstimator(variant=variant, device="cuda", flip_test=False)
            lat["gpu_rtx3060_noflip"] = _benchmark_fn(lambda: est_gpu_noflip.predict(sample_img, sample_box), sync_cuda=True)
        est_cpu = FiDIPPoseEstimator(variant=variant, device="cpu", flip_test=True)
        lat["cpu_dev_flip"] = _benchmark_fn(lambda: est_cpu.predict(sample_img, sample_box), runs=15, sync_cuda=False)
        est_cpu_noflip = FiDIPPoseEstimator(variant=variant, device="cpu", flip_test=False)
        lat["cpu_dev_noflip"] = _benchmark_fn(lambda: est_cpu_noflip.predict(sample_img, sample_box), runs=15, sync_cuda=False)

        pose_results[f"fidip_{variant}"] = {
            "source": f"poids des auteurs ({est_gpu.weights_path.name}), evalue par nous",
            "input_size": [est_gpu.image_width, est_gpu.image_height],
            "coco_oks": coco_m,
            "pck": pck_m,
            "latency_dev_machine_ms": lat,
        }
        posture_evals[f"fidip_{variant}_plus_kpts_ckpt"] = _eval_posture_on_kpts(clf_gpu, gt_records, kpts_by_id)
        print(
            f"FiDIP-{variant}: AP={coco_m['AP']:.4f} AP50={coco_m['AP50']:.4f} AP75={coco_m['AP75']:.4f} "
            f"AR={coco_m['AR']:.4f} | PCK@0.05={pck_m['PCK@0.05_bbox_diag']:.4f} PCK@0.20={pck_m['PCK@0.20_bbox_diag']:.4f} "
            f"| GPU={lat['gpu_rtx3060_flip']['mean_ms']:.1f}ms CPU={lat['cpu_dev_flip']['mean_ms']:.1f}ms"
        )
        pe = posture_evals[f"fidip_{variant}_plus_kpts_ckpt"]
        print(f"  Posture 4-classes: acc={pe['accuracy']:.3f} | Prone(ventre) recall={pe['prone_ventre_recall']:.3f} | CM={pe['confusion_matrix']}")

    # 3. Alternative de repli : YOLO11n-Pose (comparaison uniquement, licence AGPL-3.0)
    print("\n=== Comparaison YOLO11n-Pose (COCO pre-entraine, licence AGPL-3.0) ===")
    for mode in ("gt_crop", "full_image"):
        ym, yk, ylat = _eval_yolo11n_pose(gt_records, mode=mode)
        pose_results[f"yolo11n_pose_{mode}"] = {
            "source": "poids Ultralytics COCO (yolo11n-pose.pt, licence AGPL-3.0), comparaison uniquement, evalue par nous",
            **ym,
            "latency_dev_machine_ms": ylat,
        }
        posture_evals[f"yolo11n_pose_{mode}_plus_kpts_ckpt"] = _eval_posture_on_kpts(clf_gpu, gt_records, yk)
        pe = posture_evals[f"yolo11n_pose_{mode}_plus_kpts_ckpt"]
        print(
            f"YOLO11n-Pose ({mode}): det={ym['n_detected_of_100']}/100 | AP={ym['coco_oks']['AP']:.4f} "
            f"AP50={ym['coco_oks']['AP50']:.4f} | PCK@0.05={ym['pck']['PCK@0.05_bbox_diag']:.4f} "
            f"PCK@0.20={ym['pck']['PCK@0.20_bbox_diag']:.4f} | GPU={ylat['gpu_rtx3060']['mean_ms']:.1f}ms "
            f"CPU={ylat['cpu_dev']['mean_ms']:.1f}ms | Posture acc={pe['accuracy']:.3f} Prone recall={pe['prone_ventre_recall']:.3f}"
        )

    # 4. Latence du classifieur de posture seul
    sample_kxy, sample_ksc = gt_kpts_by_id[gt_records[0]["image_id"]]
    clf_lat = {
        "cpu_dev": _benchmark_fn(lambda: clf_cpu.predict(sample_kxy, sample_ksc), runs=100, sync_cuda=False),
    }
    if torch.cuda.is_available():
        clf_lat["gpu_rtx3060"] = _benchmark_fn(lambda: clf_gpu.predict(sample_kxy, sample_ksc), runs=100, sync_cuda=True)

    report = {
        "evaluation_dataset": {
            "name": "SyRIP validate100 (Test100)",
            "annotation_file": str(VAL100_ANNO.relative_to(ROOT)).replace("\\", "/"),
            "n_images": len(gt_records),
            "overlap_with_train600": len(overlap),
            "posture_distribution": posture_dist,
            "note": "Evaluation strictement sur la partie reservee validate100 (train600 exclu).",
        },
        "class_mapping_and_gaps": {
            "checkpoint_classes": list(POSTURE_CHECKPOINT_CLASSES),
            "mapping_to_nannycare": CHECKPOINT_TO_NANNYCARE_MAP,
            "missing_target_classes": list(MISSING_TARGET_POSTURE_CLASSES),
            "gap_note": "Le checkpoint des auteurs n'a pas de classe 'cote' (uniquement Supine, Prone, Sitting, Standing).",
        },
        "legal_and_license_notices": {
            "ultralytics_license": "AGPL-3.0 (YOLO11n-Pose utilise uniquement en comparaison).",
            "patent_notice": "Demande de brevet US 2024/0193809 A1 portant sur le systeme de pose et de posture du bebe (FiDIP / posture, Northeastern University). A signaler a l'encadrant.",
        },
        "pose_evaluation": pose_results,
        "posture_classifier_evaluation": {
            "source": "poids des auteurs (kpts_ckpt.pth, 2D_pose_based_model), evalue par nous",
            "checkpoint_meta": clf_gpu.ckpt_meta,
            "latency_dev_machine_ms": clf_lat,
            "results": posture_evals,
        },
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\nResultats Etape 1 sauvegardes dans {OUT_JSON}")


if __name__ == "__main__":
    main()
