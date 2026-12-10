"""Tests Etape 5 — Modules v1 (Posture, Visage, Respiration, Pipeline), integrite SHA-256 et equivalence LOGO.

Couvre explicitement :
1. Format de sortie de chaque module (posture, visage, respiration) et du pipeline v1 complet (`validate_v1_record`).
2. `valid=False` sur entrees vides, noires, floues et sans bebe (y compris berceau vide synthetique et bruit aleatoire).
3. Verification SHA-256 de tous les poids presents contre `configs/third_party_manifest.json` et integrite de `configs/respiration_v1.yaml`.
4. ROI respiration par defaut = zone centrale 50 % (`resp_roi_mode == "central_50pct"`, `roi_box_xywh=None`).
5. Equivalence pipeline respiration vs evaluation LOGO sur fenetres reelles AIR-125/AIR-400 (si cache present).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from nannycare.config import PROJECT_ROOT, load_config, processed_dir
from nannycare.models.face_infanface import (
    DEFAULT_R90JT_WEIGHTS,
    InfAnFaceLandmarkEstimator,
    estimate_face_box_from_pose,
)
from nannycare.models.posture_fidip import (
    DEFAULT_MOBILE_WEIGHTS,
    DEFAULT_POSTURE_2D_CKPT,
    POSTURE_CHECKPOINT_CLASSES,
    FiDIPPoseEstimator,
    InfantPostureClassifier,
)
from nannycare.models.respiration_v1 import (
    DEFAULT_RESPIRATION_CONFIG,
    SpectralRespirationEstimator,
    load_respiration_v1_config,
)
from nannycare.models.spectral_flow import estimate_spectral_from_1d, extract_flow_pca_and_oob
from nannycare.pipeline_v1 import NannycareV1Pipeline, validate_v1_record

MANIFEST_PATH = PROJECT_ROOT / "configs" / "third_party_manifest.json"
RESP_CFG_EXPECTED_SHA256 = "db548dfc95ab383f8670638f3d5d15a14e929803e39bde385f5463cad091b2eb"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _make_empty_crib_image(h: int = 480, w: int = 640) -> np.ndarray:
    img = np.full((h, w, 3), 215, dtype=np.uint8)
    for x in range(24, w, 52):
        cv2.rectangle(img, (x, 0), (min(w - 1, x + 12), h), (130, 105, 80), -1)
    cv2.rectangle(img, (0, 0), (w, 36), (130, 105, 80), -1)
    cv2.rectangle(img, (0, h - 42), (w, h), (130, 105, 80), -1)
    return img


def _make_noise_image(seed: int = 123, h: int = 480, w: int = 640) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)


def _make_blurry_image(h: int = 480, w: int = 640) -> np.ndarray:
    img = _make_empty_crib_image(h, w)
    return cv2.GaussianBlur(img, (51, 51), 20.0)


@pytest.fixture(scope="module")
def v1_pipeline():
    if not (DEFAULT_MOBILE_WEIGHTS.is_file() and DEFAULT_POSTURE_2D_CKPT.is_file() and DEFAULT_R90JT_WEIGHTS.is_file()):
        pytest.skip("Poids tiers v1 absents localement")
    return NannycareV1Pipeline(pose_variant="mobile", pose_flip_test=False, resp_backend="spectral_old_band", device="cpu")


# ---------------------------------------------------------------------------
# 1. Integrite SHA-256 des poids et de la config versionnee respiration_v1.yaml
# ---------------------------------------------------------------------------

def test_third_party_manifest_weights_sha256_match() -> None:
    assert MANIFEST_PATH.is_file(), f"Manifeste manquant : {MANIFEST_PATH}"
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert "poids" in manifest and len(manifest["poids"]) >= 6
    checked = 0
    for item in manifest["poids"]:
        p = PROJECT_ROOT / item["chemin"]
        if not item.get("present") or not p.is_file():
            continue
        assert p.stat().st_size == item["taille_octets"], f"Taille modifiee pour {item['nom']}"
        assert _sha256_file(p) == item["sha256"], f"SHA-256 invalide pour {item['nom']}"
        checked += 1
    assert checked >= 3, "Au moins les poids du pipeline par defaut doivent etre verifies"


def test_respiration_v1_config_versioned_and_loaded() -> None:
    cfg, sha = load_respiration_v1_config(DEFAULT_RESPIRATION_CONFIG)
    assert sha == RESP_CFG_EXPECTED_SHA256
    assert cfg["roi_mode_default"] == "central_50pct"
    est = SpectralRespirationEstimator()
    assert est.config_sha256 == sha
    assert est.conf_threshold == pytest.approx(float(cfg["conf_threshold"]))
    assert est.oob_energy_max == pytest.approx(float(cfg["oob_energy_max"]))
    assert est.fallback_median_bpm == pytest.approx(float(cfg["fallback_median_bpm"]))
    assert est.roi_frac == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# 2. Module Posture : format + valid=False sur vide/flou/berceau vide/bruit
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("case_name", ["none", "empty_0x0", "black", "blurry", "empty_crib", "random_noise"])
def test_posture_module_invalid_on_empty_blurry_or_no_baby(v1_pipeline: NannycareV1Pipeline, case_name: str) -> None:
    if case_name == "none":
        img = None
    elif case_name == "empty_0x0":
        img = np.zeros((0, 0, 3), dtype=np.uint8)
    elif case_name == "black":
        img = np.zeros((480, 640, 3), dtype=np.uint8)
    elif case_name == "blurry":
        img = _make_blurry_image()
    elif case_name == "empty_crib":
        img = _make_empty_crib_image()
    else:
        img = _make_noise_image()

    pose_out = v1_pipeline.pose_estimator.predict(img, bbox_xywh=None)
    assert pose_out["keypoints_xy"].shape == (17, 2)
    assert pose_out["scores"].shape == (17,)
    assert pose_out["valid"] is False, f"pose.valid devrait etre False pour {case_name} (reason={pose_out.get('reason')})"

    rec, _ = v1_pipeline.process_frame_and_buffer(img, timestamp_sec=0.0, run_respiration=False)
    assert validate_v1_record(rec) == []
    assert rec["posture"]["valid"] is False
    assert rec["posture"]["classe"] == "inconnue"
    assert set(rec["posture"]["probabilites"].keys()) == set(POSTURE_CHECKPOINT_CLASSES)


def test_posture_classifier_output_format() -> None:
    if not DEFAULT_POSTURE_2D_CKPT.is_file():
        pytest.skip("kpts_ckpt.pth absent")
    clf = InfantPostureClassifier(device="cpu")
    kxy = np.linspace(50.0, 250.0, 34, dtype=np.float32).reshape(17, 2)
    sc = np.full((17,), 0.8, dtype=np.float32)
    out = clf.predict(kxy, sc)
    assert out["valid"] is True
    assert out["classe"] in {"dos", "ventre", "autre_assis", "autre_debout"}
    assert out["classe_checkpoint"] in POSTURE_CHECKPOINT_CLASSES
    assert abs(sum(out["probabilites"].values()) - 1.0) < 1e-4
    assert 0.0 <= out["confiance"] <= 1.0


# ---------------------------------------------------------------------------
# 3. Module Visage : format + valid=False sur vide/flou/berceau vide/bruit
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("case_name", ["none", "empty_0x0", "black", "blurry", "empty_crib", "random_noise"])
def test_face_module_format_and_invalid_inputs(v1_pipeline: NannycareV1Pipeline, case_name: str) -> None:
    if case_name == "none":
        img = None
    elif case_name == "empty_0x0":
        img = np.zeros((0, 0, 3), dtype=np.uint8)
    elif case_name == "black":
        img = np.zeros((480, 640, 3), dtype=np.uint8)
    elif case_name == "blurry":
        img = _make_blurry_image()
    elif case_name == "empty_crib":
        img = _make_empty_crib_image()
    else:
        img = _make_noise_image()

    face_out = v1_pipeline.face_estimator.predict(img, bbox_xywh=[100.0, 100.0, 200.0, 200.0])
    assert face_out["reperes_68"].shape == (68, 2)
    assert face_out["scores_reperes"].shape == (68,)
    assert isinstance(face_out["couvert"], bool)
    assert face_out["valid"] is False, f"visage.valid devrait etre False pour {case_name}"

    rec, _ = v1_pipeline.process_frame_and_buffer(img, timestamp_sec=1.0, run_respiration=False)
    assert validate_v1_record(rec) == []
    assert rec["visage"]["valid"] is False
    assert len(rec["visage"]["reperes_68"]) == 68
    assert len(rec["visage"]["score_par_repere"]) == 68


# ---------------------------------------------------------------------------
# 4. Module Respiration : format, valid=False, ROI par defaut = zone centrale
# ---------------------------------------------------------------------------

def test_respiration_module_format_and_invalid_inputs() -> None:
    est = SpectralRespirationEstimator()
    for bad in (
        None,
        np.zeros((10, 64, 64, 3), dtype=np.uint8),       # trop court
        np.zeros((120, 64, 64, 3), dtype=np.uint8),      # noir constant
        np.stack([_make_blurry_image(128, 128)] * 24),   # tres flou
    ):
        out = est.estimate_window(bad, fps=4.0)
        assert set(out.keys()) == {"rate_bpm", "confidence", "valid", "fallback_used"}
        assert out["valid"] is False
        assert out["fallback_used"] is True
        assert 0.0 <= float(out["confidence"]) <= 1.0


def test_pipeline_default_respiration_roi_is_central_50pct(
    v1_pipeline: NannycareV1Pipeline, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert v1_pipeline.resp_roi_mode == "central_50pct"
    captured: list[object] = []

    def _spy_estimate_window(frames_rgb, fps, roi_box_xywh=None):
        captured.append(roi_box_xywh)
        return {"rate_bpm": 24.0, "confidence": 0.80, "valid": True, "fallback_used": False}

    # Forcer une pose valide pour verifier que meme avec une pose valide, le mode par defaut passe roi_box_xywh=None
    fake_pose = {
        "keypoints_xy": np.linspace(60.0, 220.0, 34, dtype=np.float32).reshape(17, 2),
        "scores": np.full((17,), 0.25, dtype=np.float32),
        "bbox_xywh": [0.0, 0.0, 320.0, 240.0],
        "confidence": 0.25,
        "valid": True,
        "reason": "ok",
    }
    monkeypatch.setattr(v1_pipeline.pose_estimator, "predict", lambda frame, bbox_xywh=None: fake_pose)
    monkeypatch.setattr(v1_pipeline.resp_estimator, "estimate_window", _spy_estimate_window)

    dummy_buf = np.zeros((20, 240, 320, 3), dtype=np.uint8)
    rec, _ = v1_pipeline.process_frame_and_buffer(
        frame_rgb=dummy_buf[0],
        timestamp_sec=30.0,
        resp_buffer_rgb=dummy_buf,
        resp_fps=4.0,
        run_respiration=True,
    )
    assert validate_v1_record(rec) == []
    assert captured == [None], f"Le pipeline par defaut doit passer roi_box_xywh=None (central 50 %), recu {captured}"


# ---------------------------------------------------------------------------
# 5. Equivalence pipeline respiration vs evaluation LOGO (fenetres reelles AIR)
# ---------------------------------------------------------------------------

def test_respiration_pipeline_matches_logo_evaluation_on_real_windows() -> None:
    cfg = load_config("configs/air400_real.yaml")
    pdir = processed_dir(cfg)
    w30_path = pdir / "windows_flow_30s.csv"
    m4_path = pdir / "windows_manifest.csv"
    flow_dir = pdir / "optical_flow_112"
    v2_path = PROJECT_ROOT / "artifacts_air/metrics/spectral_v2_nested_logo_30s.json"
    if not (w30_path.is_file() and m4_path.is_file() and flow_dir.is_dir() and v2_path.is_file()):
        pytest.skip("Cache AIR-125/AIR-400 local absent")

    w30 = pd.read_csv(w30_path)
    valid_df = w30[w30["ref_valid"]].copy().reset_index(drop=True)
    m4 = pd.read_csv(m4_path)
    rec_to_cache = dict(zip(m4["recording_id"], m4["cache_dir"]))
    v2 = json.loads(v2_path.read_text(encoding="utf-8"))
    fr_s05 = next(fr for fr in v2["nested_logo"]["smooth_3"]["folds"] if fr["test_group"] == "GRP_AIR125_S05")

    c_star = float(fr_s05["selected_conf_thr"])
    m_star = float(fr_s05["selected_motion_thr"])
    tr_med = float(valid_df.loc[valid_df["subject_id"] != "GRP_AIR125_S05", "ref_bpm"].median())

    # Verifier sur 2 videos completes de GRP_AIR125_S05 (14 fenetres de 30 s)
    sub = valid_df[valid_df["subject_id"] == "GRP_AIR125_S05"]
    sample_rids = sorted(sub["recording_id"].unique())[:2]

    est = SpectralRespirationEstimator(
        band_hz=(0.25, 0.75),
        conf_threshold=c_star,
        oob_energy_max=m_star,
        fallback_median_bpm=tr_med,
        smooth_window=3,
    )

    n_checked = 0
    for rid in sample_rids:
        g = sub[sub["recording_id"] == rid].sort_values("start_frame")
        fl_cached = np.load(flow_dir / f"{rid}.npy", mmap_mode="r")
        fr_1c = np.load(pdir / rec_to_cache[rid] / "frames.npy", mmap_mode="r")
        est.reset_state()
        last_ok = None
        hist: list[float] = []
        for _, row in g.iterrows():
            s, e = int(row["start_frame"]), int(row["end_frame"])
            # Sortie LOGO exacte
            sig_l, oob_l = extract_flow_pca_and_oob(fl_cached[s:e], fs=4.0, band_hz=(0.25, 0.75), roi_frac=0.5)
            sp_l = estimate_spectral_from_1d(sig_l, fs=4.0, band_hz=(0.25, 0.75), subharm_ratio=None)
            ok_l = bool(np.isfinite(sp_l["bpm"]) and sp_l["conf"] >= c_star and oob_l <= m_star)
            if ok_l:
                last_ok = float(sp_l["bpm"])
                hist.append(last_ok)
            else:
                hist.append(last_ok if last_ok is not None else tr_med)
            logo_rate = float(np.median(hist[-3:]))

            # Sortie pipeline respiration (ROI centrale 50 % par defaut)
            win_rgb = np.repeat(np.array(fr_1c[s:e], copy=True), 3, axis=3)
            out_p = est.estimate_window(win_rgb, fps=4.0, roi_box_xywh=None)
            oob_p = float(getattr(est, "_last_oob_energy", 0.0))

            assert out_p["valid"] is ok_l
            assert out_p["fallback_used"] is (not ok_l)
            assert abs(float(out_p["rate_bpm"]) - logo_rate) < 0.05
            if oob_l > 1e-8:
                assert 0.98 <= (oob_p / oob_l) <= 1.02
            n_checked += 1

    assert n_checked >= 10
