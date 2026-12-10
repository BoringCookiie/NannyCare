"""Evaluation Etape 2 : Visage (InfAnFace HRNet-R90JT vs HRNet adulte de reference)
+ regle simple « visage couvert » sur occlusions synthetiques.

Protocole strict :
- Evaluation des reperes UNIQUEMENT sur InfAnFace Test (200 images : Common=80, Challenging=120).
  InfAnFace Train (210 images) a servi a l'entrainement de HRNet-R90JT : aucun score de reperes
  rapporte sur Train.
- Calibration du seuil unique de la regle « visage couvert » (score moyen pics heatmap nez+bouche)
  UNIQUEMENT sur InfAnFace Train + occlusions synthetiques sur Train, puis seuil gele et evalue
  sur InfAnFace Test + occlusions synthetiques sur Test.
- Marque explicitement : « validation sur occlusions synthetiques, non valide sur donnees reelles ».
- Aucun modele d'expressions faciales pour nourrissons n'est invente.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import confusion_matrix, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from nannycare.models.face_infanface import (
    MOUTH_LANDMARK_IDS,
    NOSE_LANDMARK_IDS,
    NOSE_MOUTH_LANDMARK_IDS,
    InfAnFaceLandmarkEstimator,
)

INF_IMG_DIR = ROOT / "data/infanface/infanface-public/images"
INF_LABELS_CSV = ROOT / "data/infanface/infanface-public/labels.csv"
INF_TEST_CSV = ROOT / "third_party/Infant-Facial-Landmark/data/infanface/infanface_test.csv"
INF_TRAIN_CSV = ROOT / "third_party/Infant-Facial-Landmark/data/infanface/infanface_train.csv"
OUT_JSON = ROOT / "artifacts_air/metrics/step2_face_infanface_test200.json"


def _compute_interocular_nme(pred: np.ndarray, gt: np.ndarray) -> float:
    """NME interoculaire exacte de `lib/core/evaluation.py::compute_nme` (points 36 et 45, 0-indexe)."""
    interocular = float(np.linalg.norm(gt[36] - gt[45]))
    if interocular < 1e-6:
        return float("nan")
    return float(np.sum(np.linalg.norm(pred - gt, axis=1)) / (interocular * len(gt)))


def _apply_synthetic_nose_mouth_occlusion(
    img_rgb: np.ndarray,
    gt_pts: np.ndarray,
    rng: np.random.Generator,
    style: str = "random",
) -> tuple[np.ndarray, str]:
    """Applique une occlusion synthetique (couverture/tissu) sur la zone nez+bouche (points 27..35 et 48..67)."""
    out = img_rgb.copy()
    h, w = out.shape[:2]
    nm_pts = gt_pts[NOSE_MOUTH_LANDMARK_IDS]
    x0, y0 = float(np.min(nm_pts[:, 0])), float(np.min(nm_pts[:, 1]))
    x1, y1 = float(np.max(nm_pts[:, 0])), float(np.max(nm_pts[:, 1]))
    bw, bh = max(x1 - x0, 12.0), max(y1 - y0, 12.0)
    # Marge de 25% autour du bloc nez+bouche pour simuler un drap/couverture
    rx0 = max(0, int(round(x0 - 0.25 * bw)))
    ry0 = max(0, int(round(y0 - 0.15 * bh)))
    rx1 = min(w, int(round(x1 + 0.25 * bw)))
    ry1 = min(h, int(round(y1 + 0.30 * bh)))
    if rx1 <= rx0 + 2 or ry1 <= ry0 + 2:
        return out, "empty"

    if style == "random":
        style = str(rng.choice(["light_blanket", "dark_cloth", "textured_pastel"]))
    ph, pw = ry1 - ry0, rx1 - rx0
    if style == "light_blanket":
        base = rng.integers(210, 245, size=(1, 1, 3), dtype=np.int32)
        noise = rng.normal(0.0, 6.0, size=(ph, pw, 3))
        patch = np.clip(base + noise, 0, 255).astype(np.uint8)
    elif style == "dark_cloth":
        base = rng.integers(20, 65, size=(1, 1, 3), dtype=np.int32)
        noise = rng.normal(0.0, 5.0, size=(ph, pw, 3))
        patch = np.clip(base + noise, 0, 255).astype(np.uint8)
    else:
        base = rng.integers(110, 200, size=(1, 1, 3), dtype=np.int32)
        grid = (np.sin(np.linspace(0, 6 * np.pi, ph))[:, None] * 10.0)[..., None]
        noise = rng.normal(0.0, 8.0, size=(ph, pw, 3))
        patch = np.clip(base + grid + noise, 0, 255).astype(np.uint8)

    patch = cv2.GaussianBlur(patch, (5, 5), 0)
    out[ry0:ry1, rx0:rx1] = patch
    return out, style


def _benchmark_fn(fn, warmup: int = 5, runs: int = 30, sync_cuda: bool = False) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    if sync_cuda and torch.cuda.is_available():
        torch.cuda.synchronize()
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        if sync_cuda and torch.cuda.is_available():
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times, dtype=np.float64)
    return {
        "mean_ms": float(np.mean(arr)),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "runs": int(runs),
    }


def _load_split_records(csv_path: Path, labels_df: pd.DataFrame) -> list[dict[str, Any]]:
    df = pd.read_csv(csv_path)
    lab_lookup = {}
    for _, r in labels_df.iterrows():
        key = f"{r['image-set']}/{r['filename']}"
        lab_lookup[key] = {
            "partition": str(r["partition"]),
            "subpartition": str(r["subpartition"]),
            "turned": int(r["turned"]),
            "occluded": int(r["occluded"]),
            "expressive": int(r["expressive"]),
            "tilted": int(r["tilted"]),
        }

    records = []
    for i in range(len(df)):
        img_name = str(df.iloc[i, 0])
        scale = float(df.iloc[i, 1])
        center_w = float(df.iloc[i, 2])
        center_h = float(df.iloc[i, 3])
        pts = df.iloc[i, 4:].values.astype(np.float64).reshape(68, 2)
        img_path = INF_IMG_DIR / img_name
        if not img_path.is_file():
            raise FileNotFoundError(f"Image InfAnFace introuvable : {img_path}")
        meta = lab_lookup.get(img_name)
        if meta is None:
            raise KeyError(f"Image absente de labels.csv : {img_name}")
        records.append({
            "image_name": img_name,
            "image_path": img_path,
            "scale": scale,
            "center": (center_w, center_h),
            "gt_pts": pts,
            **meta,
        })
    return records


def _summarize_nme(nmes: list[float]) -> dict[str, float]:
    arr = np.asarray(nmes, dtype=np.float64)
    return {
        "n_images": int(arr.size),
        "nme_mean_pct": float(np.mean(arr) * 100.0),
        "nme_median_pct": float(np.median(arr) * 100.0),
        "nme_std_pct": float(np.std(arr) * 100.0),
        "fr_at_10pct": float(np.mean(arr > 0.10) * 100.0),
    }


def _eval_cover_rule(
    scores_clean: list[float],
    scores_occluded: list[float],
    threshold: float,
) -> dict[str, Any]:
    y_true = np.array([0] * len(scores_clean) + [1] * len(scores_occluded), dtype=int)
    s_all = np.array(scores_clean + scores_occluded, dtype=np.float64)
    y_pred = (s_all < threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]
    tpr = tp / max(tp + fn, 1)
    tnr = tn / max(tn + fp, 1)
    prec = tp / max(tp + fp, 1)
    f1 = 2.0 * prec * tpr / max(prec + tpr, 1e-12)
    auc = float(roc_auc_score(y_true, -s_all))
    return {
        "threshold": float(threshold),
        "n_clean": len(scores_clean),
        "n_occluded_synthetic": len(scores_occluded),
        "clean_score_mean": float(np.mean(scores_clean)),
        "occluded_score_mean": float(np.mean(scores_occluded)),
        "accuracy": float((tp + tn) / max(len(y_true), 1)),
        "balanced_accuracy": float(0.5 * (tpr + tnr)),
        "recall_covered_tpr": float(tpr),
        "specificity_clean_tnr": float(tnr),
        "precision_covered": float(prec),
        "f1_covered": float(f1),
        "roc_auc": auc,
        "confusion_matrix_labels": ["non_couvert_0", "couvert_synthetique_1"],
        "confusion_matrix": cm.tolist(),
    }


def main() -> None:
    labels_df = pd.read_csv(INF_LABELS_CSV)
    test_recs = _load_split_records(INF_TEST_CSV, labels_df)
    train_recs = _load_split_records(INF_TRAIN_CSV, labels_df)

    overlap = {r["image_name"] for r in test_recs} & {r["image_name"] for r in train_recs}
    assert len(overlap) == 0, f"Chevauchement Train/Test InfAnFace : {len(overlap)}"

    sub_counts = pd.Series([r["subpartition"] for r in test_recs]).value_counts().to_dict()
    print(f"InfAnFace Test charge : {len(test_recs)} images | overlap Train = 0 | subpartitions = {sub_counts}")

    device_gpu = "cuda" if torch.cuda.is_available() else "cpu"
    landmark_eval: dict[str, Any] = {}
    test_clean_scores_r90jt: list[float] = []
    test_clean_scores_unocc_only: list[float] = []

    # 1. Comparaison HRNet-R90JT (infantile) vs HRNet (adulte 300-W) UNIQUEMENT sur InfAnFace Test (200)
    sample_img_rgb = np.asarray(Image.open(test_recs[0]["image_path"]).convert("RGB"))
    sample_center = test_recs[0]["center"]
    sample_scale = test_recs[0]["scale"]

    for variant, label in [
        ("r90jt", "hrnet-r90jt.pth (modele infantile, poids des auteurs, evalue par nous)"),
        ("hrnet_ref", "hrnet.pth (modele adulte 300-W de reference, poids des auteurs, evalue par nous)"),
    ]:
        print(f"\n=== Evaluation InfAnFace Test (200 images) : {variant} ===")
        est_gpu = InfAnFaceLandmarkEstimator(variant=variant, device=device_gpu, min_laplacian_var=0.0)
        nme_all, nme_common, nme_challenging = [], [], []
        for rec in test_recs:
            img_rgb = np.asarray(Image.open(rec["image_path"]).convert("RGB"))
            out = est_gpu.predict(img_rgb, center_xy=rec["center"], scale=rec["scale"])
            nme = _compute_interocular_nme(out["reperes_68"], rec["gt_pts"])
            nme_all.append(nme)
            if "common" in rec["subpartition"].lower():
                nme_common.append(nme)
            else:
                nme_challenging.append(nme)
            if variant == "r90jt":
                test_clean_scores_r90jt.append(out["score_nez_bouche"])
                if rec["occluded"] == 0:
                    test_clean_scores_unocc_only.append(out["score_nez_bouche"])

        lat: dict[str, Any] = {}
        if torch.cuda.is_available():
            lat["gpu_rtx3060"] = _benchmark_fn(
                lambda: est_gpu.predict(sample_img_rgb, center_xy=sample_center, scale=sample_scale),
                sync_cuda=True,
            )
        est_cpu = InfAnFaceLandmarkEstimator(variant=variant, device="cpu", min_laplacian_var=0.0)
        lat["cpu_dev"] = _benchmark_fn(
            lambda: est_cpu.predict(sample_img_rgb, center_xy=sample_center, scale=sample_scale),
            runs=15,
            sync_cuda=False,
        )

        res_v = {
            "source": label,
            "full_test_200": _summarize_nme(nme_all),
            "common": _summarize_nme(nme_common),
            "challenging": _summarize_nme(nme_challenging),
            "latency_dev_machine_ms": lat,
        }
        landmark_eval[variant] = res_v
        print(
            f"  {variant:10s} | Full NME={res_v['full_test_200']['nme_mean_pct']:.2f}% "
            f"(med {res_v['full_test_200']['nme_median_pct']:.2f}%, FR@10={res_v['full_test_200']['fr_at_10pct']:.1f}%) "
            f"| Common={res_v['common']['nme_mean_pct']:.2f}% ({res_v['common']['n_images']}) "
            f"| Challenging={res_v['challenging']['nme_mean_pct']:.2f}% ({res_v['challenging']['n_images']}) "
            f"| GPU={lat['gpu_rtx3060']['mean_ms']:.1f}ms CPU={lat['cpu_dev']['mean_ms']:.1f}ms"
        )

    # 2. Regle simple « visage couvert » (score pics heatmap nez 27..35 + bouche 48..67)
    # Calibration du seuil UNIQUEMENT sur InfAnFace Train (210) -> gele -> test sur InfAnFace Test (200)
    print("\n=== Calibration regle visage couvert (Train uniquement -> test sur InfAnFace Test) ===")
    est_r90jt = InfAnFaceLandmarkEstimator(variant="r90jt", device=device_gpu, min_laplacian_var=0.0)
    rng_train = np.random.default_rng(42)
    tr_clean_scores, tr_occ_scores = [], []
    for rec in train_recs:
        img_rgb = np.asarray(Image.open(rec["image_path"]).convert("RGB"))
        if rec["occluded"] == 0:
            tr_clean_scores.append(est_r90jt.predict(img_rgb, center_xy=rec["center"], scale=rec["scale"])["score_nez_bouche"])
        occ_img, _ = _apply_synthetic_nose_mouth_occlusion(img_rgb, rec["gt_pts"], rng_train, style="random")
        tr_occ_scores.append(est_r90jt.predict(occ_img, center_xy=rec["center"], scale=rec["scale"])["score_nez_bouche"])

    # Choix du seuil maximisant balanced_accuracy sur Train uniquement
    best_thr, best_bal = 0.45, -1.0
    for thr in np.linspace(0.15, 0.85, 71):
        ev = _eval_cover_rule(tr_clean_scores, tr_occ_scores, float(thr))
        if ev["balanced_accuracy"] > best_bal:
            best_bal = ev["balanced_accuracy"]
            best_thr = float(thr)
    print(f"  Seuil gele sur InfAnFace Train : score_nez_bouche < {best_thr:.3f} (Train bal_acc={best_bal:.3f})")

    # Evaluation sur InfAnFace Test (200 images) : random + par style d'occlusion synthetique
    rng_test = np.random.default_rng(123)
    test_occ_random_scores: list[float] = []
    test_occ_by_style: dict[str, list[float]] = {"light_blanket": [], "dark_cloth": [], "textured_pastel": []}
    for rec in test_recs:
        img_rgb = np.asarray(Image.open(rec["image_path"]).convert("RGB"))
        occ_r, _ = _apply_synthetic_nose_mouth_occlusion(img_rgb, rec["gt_pts"], rng_test, style="random")
        test_occ_random_scores.append(est_r90jt.predict(occ_r, center_xy=rec["center"], scale=rec["scale"])["score_nez_bouche"])
        for st in ("light_blanket", "dark_cloth", "textured_pastel"):
            occ_s, _ = _apply_synthetic_nose_mouth_occlusion(img_rgb, rec["gt_pts"], rng_test, style=st)
            test_occ_by_style[st].append(est_r90jt.predict(occ_s, center_xy=rec["center"], scale=rec["scale"])["score_nez_bouche"])

    cover_test_all200 = _eval_cover_rule(test_clean_scores_r90jt, test_occ_random_scores, best_thr)
    cover_test_unocc_only = _eval_cover_rule(test_clean_scores_unocc_only, test_occ_random_scores, best_thr)
    cover_by_style = {
        st: _eval_cover_rule(test_clean_scores_r90jt, scs, best_thr)
        for st, scs in test_occ_by_style.items()
    }
    print(
        f"  InfAnFace Test (all 200 clean vs 200 occ synth.) : "
        f"bal_acc={cover_test_all200['balanced_accuracy']:.3f} | "
        f"recall_couvert={cover_test_all200['recall_covered_tpr']:.3f} | "
        f"spec_clair={cover_test_all200['specificity_clean_tnr']:.3f} | "
        f"AUC={cover_test_all200['roc_auc']:.3f}"
    )
    print(
        f"  InfAnFace Test (non-occlus naturels n={len(test_clean_scores_unocc_only)} vs 200 occ synth.) : "
        f"bal_acc={cover_test_unocc_only['balanced_accuracy']:.3f} | "
        f"recall_couvert={cover_test_unocc_only['recall_covered_tpr']:.3f} | "
        f"spec_clair={cover_test_unocc_only['specificity_clean_tnr']:.3f} | "
        f"AUC={cover_test_unocc_only['roc_auc']:.3f}"
    )

    report = {
        "evaluation_dataset": {
            "name": "InfAnFace Test (200 images : google + youtube)",
            "n_test_images": len(test_recs),
            "n_train_images_excluded_from_landmark_eval": len(train_recs),
            "overlap_train_test": len(overlap),
            "subpartitions_test": sub_counts,
            "natural_occluded_in_test": int(sum(r["occluded"] for r in test_recs)),
        },
        "landmark_evaluation": landmark_eval,
        "covered_face_rule": {
            "status": "validation sur occlusions synthetiques, non valide sur donnees reelles ; aucune precision clinique revendiquee",
            "rule_description": "Moyenne des pics de heatmap HRNet-R90JT sur les 29 reperes nez (27..35) + bouche (48..67) < seuil.",
            "threshold_calibrated_on_train_only": best_thr,
            "train_calibration_balanced_accuracy": best_bal,
            "test_all200_vs_synthetic_random": cover_test_all200,
            "test_naturally_unoccluded_vs_synthetic_random": cover_test_unocc_only,
            "test_all200_by_synthetic_style": cover_by_style,
        },
        "facial_expression_notice": "Aucun modele d'expressions faciales valide pour nourrissons n'existe ici ; aucun modele d'expression n'a ete invente ou ajoute.",
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\nResultats Etape 2 sauvegardes dans {OUT_JSON}")


if __name__ == "__main__":
    main()
