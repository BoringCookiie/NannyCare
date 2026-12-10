"""Module Pole 1 (Pose 2D FiDIP + Classification de posture 2D) pour NANNYCARE v1.

Encapsule uniquement les poids officiels des auteurs :
- Pose 2D : `hrnet_fidip.pth` et `mobile_fidip.pth` (ostadabbas/Infant-Pose-Estimation)
- Posture 2D : `ckpts/2D_pose_based_model/kpts_ckpt.pth` (ostadabbas/Infant-Posture-Estimation)

Remarques protocolaires :
- Poids des auteurs, evalues par nous (jamais « notre modele »).
- Le checkpoint de posture predit 4 classes : Supine, Prone, Sitting, Standing.
  Il n'existe PAS de classe « cote » dans ce checkpoint (ecart documente explicitement).
- Demande de brevet US 2024/0193809 A1 sur le systeme de pose et de posture du bebe (a signaler a l'encadrant).
"""
from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from typing import Any, Optional, Sequence

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from nannycare.config import PROJECT_ROOT

POSE_REPO_DIR = PROJECT_ROOT / "third_party" / "Infant-Pose-Estimation"
POSE_LIB_DIR = POSE_REPO_DIR / "lib"
POSTURE_REPO_DIR = PROJECT_ROOT / "third_party" / "Infant-Posture-Estimation"

DEFAULT_HRNET_WEIGHTS = PROJECT_ROOT / "third_party" / "weights" / "hrnet_fidip.pth"
DEFAULT_MOBILE_WEIGHTS = PROJECT_ROOT / "third_party" / "weights" / "mobile_fidip.pth"
DEFAULT_POSTURE_2D_CKPT = POSTURE_REPO_DIR / "ckpts" / "2D_pose_based_model" / "kpts_ckpt.pth"

COCO_KEYPOINT_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]
COCO_FLIP_PAIRS = [[1, 2], [3, 4], [5, 6], [7, 8], [9, 10], [11, 12], [13, 14], [15, 16]]
COCO_BODY_BONES = (
    (5, 6), (11, 12), (5, 11), (6, 12),
    (5, 7), (7, 9), (6, 8), (8, 10),
    (11, 13), (13, 15), (12, 14), (14, 16),
)

# Garde-fou de presence calibre UNIQUEMENT sur SyRIP train600 (600 pos.) + 187 negatifs
# (berceau vide synthetique, bruit, textures, arriere-plans AIR sans bebe) — JAMAIS sur validate100.
MOBILE_PRESENCE_GUARD = {
    "min_mean_score": 0.12,
    "min_kpt_peak_score": 0.18,
    "min_in_bounds_strong_kpts": 5,
    "min_med_bone_rel": 0.03,
    "max_med_bone_rel": 0.45,
}

POSTURE_CHECKPOINT_CLASSES = ("Supine", "Prone", "Sitting", "Standing")
CHECKPOINT_TO_NANNYCARE_MAP = {
    "Supine": "dos",
    "Prone": "ventre",
    "Sitting": "autre_assis",
    "Standing": "autre_debout",
}
MISSING_TARGET_POSTURE_CLASSES = ("cote",)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def _install_dsntnn_shim_if_needed() -> None:
    """Fournit `dsntnn.flat_softmax` en PyTorch pur si `dsntnn` n'est pas installe."""
    if "dsntnn" in sys.modules:
        return
    try:
        import dsntnn  # noqa: F401
        return
    except ImportError:
        pass
    mod = types.ModuleType("dsntnn")

    def flat_softmax(inp: torch.Tensor) -> torch.Tensor:
        orig_shape = inp.shape
        return F.softmax(inp.reshape(orig_shape[0], orig_shape[1], -1), dim=-1).reshape(orig_shape)

    mod.flat_softmax = flat_softmax  # type: ignore[attr-defined]
    sys.modules["dsntnn"] = mod


def _load_module_from_file(module_name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(module_name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Impossible de charger {file_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _ensure_fidip_packages() -> None:
    """Enregistre des packages isoles pour FiDIP afin d'eviter toute collision `models` avec air-400."""
    lib_str = str(POSE_LIB_DIR)
    if lib_str not in sys.path:
        sys.path.insert(0, lib_str)
    for pkg_name, sub_dir in [
        ("_fidip_models", POSE_LIB_DIR / "models"),
        ("_fidip_config", POSE_LIB_DIR / "config"),
    ]:
        if pkg_name not in sys.modules:
            pkg = types.ModuleType(pkg_name)
            pkg.__path__ = [str(sub_dir)]  # type: ignore[attr-defined]
            sys.modules[pkg_name] = pkg


def _xywh_to_center_scale(
    bbox_xywh: Sequence[float],
    aspect_ratio: float,
    pixel_std: float = 200.0,
) -> tuple[np.ndarray, np.ndarray]:
    x, y, w, h = [float(v) for v in bbox_xywh[:4]]
    center = np.array([x + (w - 1.0) * 0.5, y + (h - 1.0) * 0.5], dtype=np.float32)
    if w > aspect_ratio * h:
        h = w / aspect_ratio
    elif w < aspect_ratio * h:
        w = h * aspect_ratio
    scale = np.array([w / pixel_std, h / pixel_std], dtype=np.float32) * 1.25
    return center, scale


def is_image_blurry_or_empty(image_rgb: Optional[np.ndarray], min_laplacian_var: float = 8.0) -> bool:
    """Detecte une entree vide, trop petite, constante ou tres floue."""
    if image_rgb is None or not isinstance(image_rgb, np.ndarray):
        return True
    if image_rgb.ndim != 3 or image_rgb.shape[0] < 16 or image_rgb.shape[1] < 16 or image_rgb.shape[2] != 3:
        return True
    if not np.isfinite(image_rgb).all():
        return True
    gray = cv2.cvtColor(image_rgb.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    if float(np.std(gray)) < 2.0:
        return True
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return lap_var < min_laplacian_var


class FiDIPPoseEstimator:
    """Estimateur de pose 2D infantile (17 points COCO) utilisant les poids officiels FiDIP."""

    def __init__(
        self,
        variant: str = "hrnet",
        weights_path: Optional[str | Path] = None,
        device: Optional[str] = None,
        flip_test: bool = True,
        min_laplacian_var: float = 8.0,
        enable_presence_guard: bool = True,
    ) -> None:
        variant_l = variant.lower().strip()
        if variant_l not in ("hrnet", "mobile"):
            raise ValueError(f"variant attendu 'hrnet' ou 'mobile', recu {variant!r}")
        self.variant = variant_l
        self.flip_test = bool(flip_test)
        self.min_laplacian_var = float(min_laplacian_var)
        self.enable_presence_guard = bool(enable_presence_guard)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        _ensure_fidip_packages()
        _install_dsntnn_shim_if_needed()

        import importlib
        default_cfg = importlib.import_module("_fidip_config.default")._C
        from core.inference import get_final_preds  # type: ignore
        from utils.transforms import flip_back, get_affine_transform  # type: ignore

        self._get_final_preds = get_final_preds
        self._flip_back = flip_back
        self._get_affine_transform = get_affine_transform

        cfg = default_cfg.clone()
        cfg.defrost()
        if self.variant == "hrnet":
            cfg_file = POSE_REPO_DIR / "experiments" / "coco" / "hrnet" / "w48_384x288_adam_lr1e-3_infant.yaml"
            self.weights_path = Path(weights_path) if weights_path else DEFAULT_HRNET_WEIGHTS
            cfg.merge_from_file(str(cfg_file))
            mod_hr = importlib.import_module("_fidip_models.adaptive_pose_hrnet")
            model_p, _ = mod_hr.get_adaptive_pose_net(cfg, is_train=False)
        else:
            cfg_file = POSE_REPO_DIR / "experiments" / "coco" / "mobilenet" / "mobile_224x224_adam_lr1e-3_infant.yaml"
            self.weights_path = Path(weights_path) if weights_path else DEFAULT_MOBILE_WEIGHTS
            cfg.merge_from_file(str(cfg_file))
            mod_mb = importlib.import_module("_fidip_models.adaptive_pose_mobile")
            model_p, _ = mod_mb.get_adaptive_pose_net(cfg, is_train=False)
        cfg.freeze()
        self.cfg = cfg
        self.image_width = int(cfg.MODEL.IMAGE_SIZE[0])
        self.image_height = int(cfg.MODEL.IMAGE_SIZE[1])
        self.aspect_ratio = float(self.image_width) / float(self.image_height)

        if not self.weights_path.is_file():
            raise FileNotFoundError(f"Poids FiDIP introuvables : {self.weights_path}")
        state = torch.load(str(self.weights_path), map_location="cpu", weights_only=False)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        cleaned = {k.replace("module.", "", 1): v for k, v in state.items()}
        self.load_info = model_p.load_state_dict(cleaned, strict=False)
        self.model = model_p.to(self.device).eval()

    def _preprocess_crop(self, image_rgb: np.ndarray, bbox_xywh: Sequence[float]) -> tuple[torch.Tensor, np.ndarray, np.ndarray]:
        center, scale = _xywh_to_center_scale(bbox_xywh, self.aspect_ratio)
        trans = self._get_affine_transform(center, scale, 0, [self.image_width, self.image_height])
        crop = cv2.warpAffine(
            image_rgb,
            trans,
            (self.image_width, self.image_height),
            flags=cv2.INTER_LINEAR,
        )
        chw = np.transpose(crop.astype(np.float32) / 255.0, (2, 0, 1))
        chw = (chw - IMAGENET_MEAN) / IMAGENET_STD
        tensor = torch.from_numpy(np.ascontiguousarray(chw)).unsqueeze(0)
        return tensor, center, scale

    def predict(
        self,
        image_rgb: Optional[np.ndarray],
        bbox_xywh: Optional[Sequence[float]] = None,
    ) -> dict[str, Any]:
        """Predit les 17 keypoints COCO sur une image RGB."""
        if is_image_blurry_or_empty(image_rgb, min_laplacian_var=self.min_laplacian_var):
            return {
                "keypoints_xy": np.zeros((17, 2), dtype=np.float32),
                "scores": np.zeros((17,), dtype=np.float32),
                "bbox_xywh": [0.0, 0.0, 0.0, 0.0],
                "confidence": 0.0,
                "valid": False,
                "reason": "empty_or_blurry_image",
            }
        assert image_rgb is not None
        h, w = image_rgb.shape[:2]
        if bbox_xywh is None:
            box = [0.0, 0.0, float(w), float(h)]
        else:
            bx, by, bw, bh = [float(v) for v in bbox_xywh[:4]]
            if bw <= 1.0 or bh <= 1.0:
                return {
                    "keypoints_xy": np.zeros((17, 2), dtype=np.float32),
                    "scores": np.zeros((17,), dtype=np.float32),
                    "bbox_xywh": [bx, by, bw, bh],
                    "confidence": 0.0,
                    "valid": False,
                    "reason": "invalid_bbox",
                }
            box = [bx, by, bw, bh]

        inp, center, scale = self._preprocess_crop(image_rgb, box)
        inp = inp.to(self.device)
        with torch.no_grad():
            _, hm = self.model(inp)
            if self.flip_test:
                inp_flip = torch.flip(inp, dims=[3])
                _, hm_flip = self.model(inp_flip)
                hm_flip_np = self._flip_back(hm_flip.detach().cpu().numpy(), COCO_FLIP_PAIRS)
                hm_np = 0.5 * (hm.detach().cpu().numpy() + hm_flip_np)
            else:
                hm_np = hm.detach().cpu().numpy()

        preds, maxvals = self._get_final_preds(
            self.cfg,
            hm_np.copy(),
            np.asarray([center], dtype=np.float32),
            np.asarray([scale], dtype=np.float32),
        )
        kpts_xy = preds[0].astype(np.float32)
        scores = maxvals[0, :, 0].astype(np.float32)

        mean_score = float(np.mean(scores)) if scores.size else 0.0
        finite_ok = bool(np.isfinite(kpts_xy).all() and np.isfinite(scores).all())
        if not finite_ok:
            valid, reason = False, "non_finite_pose"
        elif not self.enable_presence_guard:
            min_conf = 0.005 if self.variant == "mobile" else 0.10
            valid = bool(mean_score >= min_conf)
            reason = "ok" if valid else "low_pose_confidence"
        else:
            # Garde-fou de presence (calibre sur SyRIP train600 + negatifs, sans acces a validate100) :
            # 1) confiance moyenne minimale ;
            # 2) au moins K keypoints dans les bornes image avec pic de heatmap suffisant ;
            # 3) coherence geometrique minimale du squelette (longueur mediane des 12 segments corps / diagonale).
            diag = float(np.hypot(box[2], box[3]))
            in_bounds = (
                (kpts_xy[:, 0] >= 0.0)
                & (kpts_xy[:, 0] < float(w))
                & (kpts_xy[:, 1] >= 0.0)
                & (kpts_xy[:, 1] < float(h))
            )
            bone_lens = [
                float(np.linalg.norm(kpts_xy[a] - kpts_xy[b]) / max(diag, 1e-6))
                for a, b in COCO_BODY_BONES
            ]
            med_bone_rel = float(np.median(bone_lens))
            if self.variant == "mobile":
                g = MOBILE_PRESENCE_GUARD
                n_strong = int(np.sum(in_bounds & (scores >= g["min_kpt_peak_score"])))
                if mean_score < g["min_mean_score"]:
                    valid, reason = False, "presence_guard_low_mean_score"
                elif n_strong < g["min_in_bounds_strong_kpts"]:
                    valid, reason = False, "presence_guard_too_few_strong_kpts"
                elif not (g["min_med_bone_rel"] <= med_bone_rel <= g["max_med_bone_rel"]):
                    valid, reason = False, "presence_guard_incoherent_skeleton"
                else:
                    valid, reason = True, "ok"
            else:
                n_strong = int(np.sum(in_bounds & (scores >= 0.20)))
                if mean_score < 0.10 or n_strong < 5 or not (0.03 <= med_bone_rel <= 0.45):
                    valid, reason = False, "presence_guard_rejected"
                else:
                    valid, reason = True, "ok"
        return {
            "keypoints_xy": kpts_xy,
            "scores": scores,
            "bbox_xywh": [float(v) for v in box],
            "confidence": float(np.clip(mean_score, 0.0, 1.0)),
            "valid": valid,
            "reason": reason,
        }


class InfantPostureClassifier:
    """Classifieur de posture 2D des auteurs (`kpts_ckpt.pth`, 4 classes : Supine/Prone/Sitting/Standing)."""

    def __init__(
        self,
        checkpoint_path: str | Path = DEFAULT_POSTURE_2D_CKPT,
        device: Optional[str] = None,
    ) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.checkpoint_path = Path(checkpoint_path)
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(f"Checkpoint posture introuvable : {self.checkpoint_path}")

        mod = _load_module_from_file(
            "_air_posture_classifier_kpts",
            POSTURE_REPO_DIR / "models" / "classifier_kpts.py",
        )
        self.model = mod.Classifier_kpts()
        ckpt = torch.load(str(self.checkpoint_path), map_location="cpu", weights_only=False)
        state = ckpt["net"] if isinstance(ckpt, dict) and "net" in ckpt else ckpt
        cleaned = {k.replace("module.", "", 1): v for k, v in state.items()}
        self.model.load_state_dict(cleaned, strict=True)
        self.model = self.model.to(self.device).eval()
        self.ckpt_meta = {
            "reported_acc": float(ckpt["acc"]) if isinstance(ckpt, dict) and "acc" in ckpt else None,
            "epoch": int(ckpt["epoch"]) if isinstance(ckpt, dict) and "epoch" in ckpt else None,
        }

    @staticmethod
    def encode_body_keypoints(
        keypoints_xy: np.ndarray,
        scores: Optional[np.ndarray] = None,
        score_threshold: float = 0.0,
    ) -> tuple[np.ndarray, int]:
        """Normalisation exacte de `load_kpts` (`load_custom_dataset.py`, 12 points corps j=5..16)."""
        kpts = np.asarray(keypoints_xy, dtype=np.float32)
        if kpts.shape != (17, 2) or not np.isfinite(kpts).all():
            return np.zeros((24,), dtype=np.float32), 0
        sc = np.ones((17,), dtype=np.float32) if scores is None else np.asarray(scores, dtype=np.float32).reshape(-1)
        body_xy = np.zeros((12, 2), dtype=np.float32)
        n_valid = 0
        for idx, j in enumerate(range(5, 17)):
            if float(sc[j]) > score_threshold:
                body_xy[idx, 0] = kpts[j, 0]
                body_xy[idx, 1] = kpts[j, 1]
                n_valid += 1
        xs = body_xy[:, 0]
        ys = body_xy[:, 1]
        len_x = float(np.max(xs) - np.min(xs))
        len_y = float(np.max(ys) - np.min(ys))
        if len_x < 1e-6 or len_y < 1e-6 or n_valid == 0:
            return np.zeros((24,), dtype=np.float32), 0
        feat = np.empty((24,), dtype=np.float32)
        feat[0::2] = xs / len_x - 0.5
        feat[1::2] = ys / len_y - 0.5
        return feat, n_valid

    def predict(
        self,
        keypoints_xy: np.ndarray,
        scores: Optional[np.ndarray] = None,
        min_valid_body_kpts: int = 6,
    ) -> dict[str, Any]:
        """Predit la posture (classe NANNYCARE + classe checkpoint + probabilites + confiance + valid)."""
        feat, n_valid = self.encode_body_keypoints(keypoints_xy, scores)
        if n_valid < min_valid_body_kpts:
            return {
                "classe": "inconnue",
                "classe_checkpoint": None,
                "probabilites": {c: 0.0 for c in POSTURE_CHECKPOINT_CLASSES},
                "confiance": 0.0,
                "valid": False,
                "reason": f"too_few_body_keypoints ({n_valid} < {min_valid_body_kpts})",
            }
        x = torch.from_numpy(feat).unsqueeze(0).to(self.device)
        with torch.no_grad():
            probs = self.model(x).detach().cpu().numpy().reshape(-1)
        probs = np.clip(probs.astype(np.float64), 0.0, 1.0)
        s = float(np.sum(probs))
        if s > 0:
            probs = probs / s
        best_idx = int(np.argmax(probs))
        ckpt_cls = POSTURE_CHECKPOINT_CLASSES[best_idx]
        mapped_cls = CHECKPOINT_TO_NANNYCARE_MAP[ckpt_cls]
        conf = float(probs[best_idx])
        return {
            "classe": mapped_cls,
            "classe_checkpoint": ckpt_cls,
            "probabilites": {c: float(probs[i]) for i, c in enumerate(POSTURE_CHECKPOINT_CLASSES)},
            "confiance": conf,
            "valid": True,
            "reason": "ok",
        }
