"""Module Pole 2 (Visage : 68 reperes InfAnFace + regle simple visage couvert) pour NANNYCARE v1.

Encapsule uniquement les poids officiels des auteurs (ostadabbas/Infant-Facial-Landmark-Detection-and-Tracking) :
- `hrnet-r90jt.pth` : HRNet-R90JT entraine conjointement sur 300-W + InfAnFace Train (210 images)
- `hrnet.pth` : HRNet de reference entraine sur 300-W adulte (comparaison)

Remarques protocolaires :
- Poids des auteurs, evalues par nous (jamais « notre modele »).
- Aucun poids ni etiquette reelle n'existe pour « visage couvert » : la regle basee sur
  les pics de heatmap nez (27..35) + bouche (48..67) est validee uniquement sur occlusions
  synthetiques (non validee sur donnees reelles, aucune precision clinique revendiquee).
- Aucun modele d'expressions faciales pour nourrissons n'est implemente ni invente.
"""
from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import torch
from PIL import Image

from nannycare.config import PROJECT_ROOT
from nannycare.models.posture_fidip import is_image_blurry_or_empty

FACE_REPO_DIR = PROJECT_ROOT / "third_party" / "Infant-Facial-Landmark"
DEFAULT_R90JT_WEIGHTS = PROJECT_ROOT / "third_party" / "weights" / "hrnet-r90jt.pth"
DEFAULT_HRNET_REF_WEIGHTS = PROJECT_ROOT / "third_party" / "weights" / "hrnet.pth"

NOSE_LANDMARK_IDS = list(range(27, 36))        # 9 points (27..35)
MOUTH_LANDMARK_IDS = list(range(48, 68))       # 20 points (48..67)
NOSE_MOUTH_LANDMARK_IDS = NOSE_LANDMARK_IDS + MOUTH_LANDMARK_IDS  # 29 points
UPPER_FACE_LANDMARK_IDS = list(range(17, 27)) + list(range(36, 48))  # sourcils + yeux

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _load_isolated_module(module_name: str, file_path: Path):
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Impossible de charger {file_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _get_transform(center: Sequence[float], scale: float, output_size: Sequence[int]) -> np.ndarray:
    h = 200.0 * float(scale)
    t = np.zeros((3, 3), dtype=np.float64)
    t[0, 0] = float(output_size[1]) / h
    t[1, 1] = float(output_size[0]) / h
    t[0, 2] = float(output_size[1]) * (-float(center[0]) / h + 0.5)
    t[1, 2] = float(output_size[0]) * (-float(center[1]) / h + 0.5)
    t[2, 2] = 1.0
    return t


def _transform_pixel(
    pt: Sequence[float],
    center: Sequence[float],
    scale: float,
    output_size: Sequence[int],
    invert: int = 0,
) -> np.ndarray:
    t = _get_transform(center, scale, output_size)
    if invert:
        t = np.linalg.inv(t)
    new_pt = np.array([float(pt[0]) - 1.0, float(pt[1]) - 1.0, 1.0], dtype=np.float64)
    out = np.dot(t, new_pt)
    return out[:2].astype(int) + 1


def _transform_pixel_float(
    pt: Sequence[float],
    center: Sequence[float],
    scale: float,
    output_size: Sequence[int],
    invert: int = 1,
) -> np.ndarray:
    """Version exacte des auteurs (`transform_preds` appelle `transform_pixel` avec `.astype(int) + 1`)."""
    t = _get_transform(center, scale, output_size)
    if invert:
        t = np.linalg.inv(t)
    new_pt = np.array([float(pt[0]) - 1.0, float(pt[1]) - 1.0, 1.0], dtype=np.float64)
    out = np.dot(t, new_pt)
    return out[:2] + 1.0


def _pil_resize_rgb(img_arr: np.ndarray, size_hw: Sequence[int]) -> np.ndarray:
    arr_u8 = np.clip(img_arr, 0, 255).astype(np.uint8)
    pil = Image.fromarray(arr_u8)
    resized = pil.resize((int(size_hw[1]), int(size_hw[0])), Image.BILINEAR)
    return np.asarray(resized, dtype=np.float32)


def crop_infanface(
    img_rgb: np.ndarray,
    center: Sequence[float],
    scale: float,
    output_size: Sequence[int] = (256, 256),
) -> np.ndarray:
    """Equivalence moderne de `lib/utils/transforms.py::crop` sans `scipy.misc.imresize`."""
    center_new = np.array([float(center[0]), float(center[1])], dtype=np.float64)
    scale = float(scale)
    img = np.asarray(img_rgb, dtype=np.float32)
    ht, wd = img.shape[0], img.shape[1]
    sf = scale * 200.0 / float(output_size[0])
    if sf >= 2.0:
        new_size = int(math.floor(max(ht, wd) / sf))
        new_ht = int(math.floor(ht / sf))
        new_wd = int(math.floor(wd / sf))
        if new_size < 2 or new_ht < 1 or new_wd < 1:
            return np.zeros((int(output_size[0]), int(output_size[1]), 3), dtype=np.float32)
        img = _pil_resize_rgb(img, (new_ht, new_wd))
        center_new[0] = center_new[0] / sf
        center_new[1] = center_new[1] / sf
        scale = scale / sf

    ul = _transform_pixel([0, 0], center_new, scale, output_size, invert=1)
    br = _transform_pixel(output_size, center_new, scale, output_size, invert=1)

    new_h = max(1, int(br[1] - ul[1]))
    new_w = max(1, int(br[0] - ul[0]))
    new_img = np.zeros((new_h, new_w, 3), dtype=np.float32)

    new_x0 = max(0, -int(ul[0]))
    new_x1 = min(int(br[0]), img.shape[1]) - int(ul[0])
    new_y0 = max(0, -int(ul[1]))
    new_y1 = min(int(br[1]), img.shape[0]) - int(ul[1])

    old_x0 = max(0, int(ul[0]))
    old_x1 = min(img.shape[1], int(br[0]))
    old_y0 = max(0, int(ul[1]))
    old_y1 = min(img.shape[0], int(br[1]))

    if new_y1 > new_y0 and new_x1 > new_x0 and old_y1 > old_y0 and old_x1 > old_x0:
        new_img[new_y0:new_y1, new_x0:new_x1] = img[old_y0:old_y1, old_x0:old_x1]

    return _pil_resize_rgb(new_img, output_size)


def decode_infanface_heatmaps(
    heatmaps: torch.Tensor,
    center: Sequence[float],
    scale: float,
    res: Sequence[int] = (64, 64),
) -> tuple[np.ndarray, np.ndarray]:
    """Decode les 68 heatmaps (1, 68, 64, 64) exactement comme `lib/core/evaluation.py::decode_preds`."""
    hm = heatmaps.detach().cpu()
    b, k, h, w = hm.shape
    assert b == 1
    maxval, idx = torch.max(hm.view(1, k, -1), dim=2)
    scores = maxval[0].numpy().astype(np.float32)
    idx_1 = idx[0].float() + 1.0
    coords = torch.zeros((k, 2), dtype=torch.float32)
    coords[:, 0] = (idx_1 - 1.0) % w + 1.0
    coords[:, 1] = torch.floor((idx_1 - 1.0) / w) + 1.0
    mask = (maxval[0] > 0).float().unsqueeze(1)
    coords *= mask

    for p in range(k):
        px = int(math.floor(float(coords[p, 0])))
        py = int(math.floor(float(coords[p, 1])))
        if 1 < px < res[0] and 1 < py < res[1]:
            dx = float(hm[0, p, py - 1, px] - hm[0, p, py - 1, px - 2])
            dy = float(hm[0, p, py, px - 1] - hm[0, p, py - 2, px - 1])
            coords[p, 0] += (1.0 if dx > 0 else (-1.0 if dx < 0 else 0.0)) * 0.25
            coords[p, 1] += (1.0 if dy > 0 else (-1.0 if dy < 0 else 0.0)) * 0.25
    coords += 0.5

    preds = np.zeros((k, 2), dtype=np.float32)
    for p in range(k):
        preds[p] = _transform_pixel_float(coords[p].tolist(), center, scale, res, invert=1)
    return preds, scores


def bbox_to_center_scale(bbox_xywh: Sequence[float]) -> tuple[tuple[float, float], float]:
    """Convertit une bbox visage [x, y, w, h] en (center_xy, scale) compatible InfAnFace."""
    x, y, w, h = [float(v) for v in bbox_xywh[:4]]
    cx = x + 0.5 * w
    cy = y + 0.5 * h
    scale = max(w, h) / 200.0
    return (cx, cy), max(scale, 0.05)


def estimate_face_box_from_pose(
    keypoints_xy: np.ndarray,
    scores: np.ndarray,
    img_w: int,
    img_h: int,
    min_score: float = 0.01,
) -> Optional[list[float]]:
    """Derive une boite englobante visage approximative depuis les 5 points tete COCO (0..4) + epaules (5,6)."""
    kxy = np.asarray(keypoints_xy, dtype=np.float32)
    ksc = np.asarray(scores, dtype=np.float32)
    head_pts = [kxy[i] for i in range(5) if ksc[i] > min_score and np.isfinite(kxy[i]).all()]
    if len(head_pts) < 2:
        return None
    pts = np.asarray(head_pts, dtype=np.float32)
    cx = float(np.mean(pts[:, 0]))
    cy = float(np.mean(pts[:, 1]))
    span = float(max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1])))
    # Ajouter reference largeur epaules si disponible pour eviter une boite trop etroite
    if ksc[5] > min_score and ksc[6] > min_score:
        sh_dist = float(np.linalg.norm(kxy[5] - kxy[6]))
        side = max(span * 2.2, sh_dist * 0.85, 32.0)
    else:
        side = max(span * 2.4, 48.0)
    x1 = max(0.0, cx - 0.5 * side)
    y1 = max(0.0, cy - 0.5 * side)
    x2 = min(float(img_w), cx + 0.5 * side)
    y2 = min(float(img_h), cy + 0.5 * side)
    if x2 - x1 < 16.0 or y2 - y1 < 16.0:
        return None
    return [x1, y1, x2 - x1, y2 - y1]


class InfAnFaceLandmarkEstimator:
    """Estimateur de 68 reperes faciaux infantiles (InfAnFace) + regle simple visage couvert."""

    def __init__(
        self,
        variant: str = "r90jt",
        weights_path: Optional[str | Path] = None,
        device: Optional[str] = None,
        cover_threshold: float = 0.17,
        min_valid_face_conf: float = 0.15,
        min_laplacian_var: float = 8.0,
    ) -> None:
        v = variant.lower().strip()
        if v not in ("r90jt", "hrnet_ref"):
            raise ValueError(f"variant attendu 'r90jt' ou 'hrnet_ref', recu {variant!r}")
        self.variant = v
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.cover_threshold = float(cover_threshold)
        self.min_valid_face_conf = float(min_valid_face_conf)
        self.min_laplacian_var = float(min_laplacian_var)

        self.weights_path = Path(weights_path) if weights_path else (
            DEFAULT_R90JT_WEIGHTS if self.variant == "r90jt" else DEFAULT_HRNET_REF_WEIGHTS
        )
        if not self.weights_path.is_file():
            raise FileNotFoundError(f"Poids InfAnFace introuvables : {self.weights_path}")

        defaults_mod = _load_isolated_module("_infanface_defaults", FACE_REPO_DIR / "lib" / "config" / "defaults.py")
        hrnet_mod = _load_isolated_module("_infanface_hrnet", FACE_REPO_DIR / "lib" / "models" / "hrnet.py")

        cfg = defaults_mod._C.clone()
        cfg.defrost()
        cfg.merge_from_file(str(FACE_REPO_DIR / "experiments" / "300w" / "hrnet-r90jt.yaml"))
        cfg.MODEL.INIT_WEIGHTS = False
        cfg.freeze()
        self.cfg = cfg

        self.model = hrnet_mod.get_face_alignment_net(cfg)
        state = torch.load(str(self.weights_path), map_location="cpu", weights_only=False)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        cleaned = {k.replace("module.", "", 1): v for k, v in state.items()}
        self.model.load_state_dict(cleaned, strict=True)
        self.model = self.model.to(self.device).eval()

    def predict(
        self,
        image_rgb: Optional[np.ndarray],
        center_xy: Optional[Sequence[float]] = None,
        scale: Optional[float] = None,
        bbox_xywh: Optional[Sequence[float]] = None,
    ) -> dict[str, Any]:
        """Predit les 68 reperes, leur score (pic heatmap), et la regle simple `couvert`."""
        if is_image_blurry_or_empty(image_rgb, min_laplacian_var=self.min_laplacian_var):
            return {
                "reperes_68": np.zeros((68, 2), dtype=np.float32),
                "scores_reperes": np.zeros((68,), dtype=np.float32),
                "score_nez": 0.0,
                "score_bouche": 0.0,
                "score_nez_bouche": 0.0,
                "score_haut_visage": 0.0,
                "couvert": False,
                "confiance": 0.0,
                "valid": False,
                "reason": "empty_or_blurry_image",
            }
        assert image_rgb is not None
        h, w = image_rgb.shape[:2]
        if center_xy is not None and scale is not None:
            c_xy = (float(center_xy[0]), float(center_xy[1]))
            sc = float(scale) * 1.25  # meme facteur 1.25 que Face300W.__getitem__
        elif bbox_xywh is not None:
            bx, by, bw, bh = [float(v) for v in bbox_xywh[:4]]
            if bw <= 1.0 or bh <= 1.0:
                return {
                    "reperes_68": np.zeros((68, 2), dtype=np.float32),
                    "scores_reperes": np.zeros((68,), dtype=np.float32),
                    "score_nez": 0.0,
                    "score_bouche": 0.0,
                    "score_nez_bouche": 0.0,
                    "score_haut_visage": 0.0,
                    "couvert": False,
                    "confiance": 0.0,
                    "valid": False,
                    "reason": "invalid_face_bbox",
                }
            c_xy, base_sc = bbox_to_center_scale(bbox_xywh)
            sc = base_sc * 1.25
        else:
            c_xy, base_sc = bbox_to_center_scale([0.0, 0.0, float(w), float(h)])
            sc = base_sc * 1.25

        crop = crop_infanface(image_rgb, c_xy, sc, output_size=(256, 256))
        norm = (crop / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        tensor = torch.from_numpy(np.ascontiguousarray(norm.transpose(2, 0, 1), dtype=np.float32)).unsqueeze(0).to(self.device)

        with torch.no_grad():
            hm = self.model(tensor)

        preds, scores = decode_infanface_heatmaps(hm, c_xy, sc, res=(64, 64))
        score_nez = float(np.mean(scores[NOSE_LANDMARK_IDS]))
        score_bouche = float(np.mean(scores[MOUTH_LANDMARK_IDS]))
        score_nez_bouche = float(np.mean(scores[NOSE_MOUTH_LANDMARK_IDS]))
        score_haut = float(np.mean(scores[UPPER_FACE_LANDMARK_IDS]))
        overall_conf = float(np.clip(np.mean(scores), 0.0, 1.0))

        # Visage exploitable si le haut du visage ou l'ensemble a un signal minimal
        valid = bool(
            np.isfinite(preds).all()
            and np.isfinite(scores).all()
            and max(overall_conf, score_haut) >= self.min_valid_face_conf
        )
        couvert = bool(valid and (score_nez_bouche < self.cover_threshold))
        return {
            "reperes_68": preds,
            "scores_reperes": scores,
            "score_nez": score_nez,
            "score_bouche": score_bouche,
            "score_nez_bouche": score_nez_bouche,
            "score_haut_visage": score_haut,
            "couvert": couvert,
            "confiance": overall_conf,
            "valid": valid,
            "reason": "ok" if valid else "low_face_confidence",
        }
