"""Tests unitaires des fonctions pures d'export des fichiers de demonstration (demo_export_v0)."""
from __future__ import annotations

import numpy as np
import pytest

from nannycare.demo_export_v0 import (
    apply_face_blur_and_measure,
    attach_event_delays,
    normalize_face_landmarks,
    normalize_pose_keypoints,
    resolve_blur_box_with_fallback,
    select_calm_air_clip,
    summarize_blur_measurements,
)


def test_select_calm_air_clip_rules_and_tiebreak() -> None:
    cands = [
        {"path": "data/air_raw/AIR_400/S10/20.mp4", "dur_sec": 60.0, "n_alerts": 1, "n_valid_resp": 7},
        {"path": "data/air_raw/AIR_400/S02/26.mp4", "dur_sec": 60.8, "n_alerts": 0, "n_valid_resp": 7},
        {"path": "data/air_raw/AIR_400/S02/1.mp4", "dur_sec": 61.0, "n_alerts": 0, "n_valid_resp": 7},
        {"path": "data/air_raw/AIR_125/S05/001.mp4", "dur_sec": 60.0, "n_alerts": 0, "n_valid_resp": 5},
        {"path": "data/air_raw/AIR_125/S01/short.mp4", "dur_sec": 30.0, "n_alerts": 0, "n_valid_resp": 7},
    ]
    winner = select_calm_air_clip(cands)
    assert winner is not None
    # Zero alerte + max n_valid_resp (7) + ex aequo par ordre alphabetique -> 1.mp4 avant 26.mp4
    assert winner["path"] == "data/air_raw/AIR_400/S02/1.mp4"

    # Aucun clip eligible -> None
    assert select_calm_air_clip([cands[0], cands[4]]) is None


def test_normalize_keypoints_and_landmarks_with_letterbox() -> None:
    # Image carree 400x400 ajustee en letterbox dans 960x540 :
    # scale = 540/400 = 1.35 -> new_w=540, new_h=540, pad_x=(960-540)//2 = 210, pad_y=0
    # Centre (200, 200) -> (200*1.35 + 210)/960 = 480/960 = 0.5, (200*1.35)/540 = 0.5
    # Coin haut-gauche (0, 0) -> (210/960 = 0.21875, 0.0)
    kpts_17 = np.zeros((17, 2), dtype=np.float32)
    kpts_17[0] = [200.0, 200.0]
    kpts_17[1] = [0.0, 0.0]
    kpts_17[2] = [999.0, -50.0]  # hors bornes -> clamp [0, 1]
    scores_17 = np.full((17,), 0.42, dtype=np.float32)

    norm_p = normalize_pose_keypoints(kpts_17, scores_17, src_w=400, src_h=400, dst_w=960, dst_h=540, valid=True)
    assert len(norm_p) == 17
    assert norm_p[0][0] == pytest.approx(0.5, abs=1e-4)
    assert norm_p[0][1] == pytest.approx(0.5, abs=1e-4)
    assert norm_p[0][2] == pytest.approx(0.42, abs=1e-4)
    assert norm_p[1][0] == pytest.approx(210.0 / 960.0, abs=1e-4)
    assert norm_p[1][1] == pytest.approx(0.0, abs=1e-4)
    assert all(0.0 <= p[0] <= 1.0 and 0.0 <= p[1] <= 1.0 for p in norm_p)

    pts_68 = np.full((68, 2), 200.0, dtype=np.float32)
    norm_f = normalize_face_landmarks(pts_68, src_w=400, src_h=400, dst_w=960, dst_h=540, valid=True)
    assert len(norm_f) == 68
    assert norm_f[0] == [pytest.approx(0.5, abs=1e-4), pytest.approx(0.5, abs=1e-4)]

    # Pose/visage invalides -> zeros
    assert normalize_pose_keypoints(kpts_17, scores_17, 400, 400, valid=False)[0] == [0.0, 0.0, 0.0]
    assert normalize_face_landmarks(pts_68, 400, 400, valid=False)[0] == [0.0, 0.0]


def test_attach_event_delays_detected_and_missed() -> None:
    injected = [
        {"segment": "seg_a_ventre", "cause": "posture_ventre", "start_sec": 0.0, "end_sec": 30.0, "expected_levels": ["ATTENTION", "URGENT"]},
        {"segment": "seg_b_couvert_ok", "cause": "visage_couvert", "start_sec": 30.0, "end_sec": 55.0, "expected_levels": ["URGENT"]},
        {"segment": "seg_c_couvert_miss", "cause": "visage_couvert", "start_sec": 55.0, "end_sec": 80.0, "expected_levels": ["URGENT"]},
    ]
    events = [
        {"timestamp": 7.0, "niveau": "ATTENTION", "causes": ["posture_ventre"]},
        {"timestamp": 20.0, "niveau": "URGENT", "causes": ["posture_ventre"]},
        {"timestamp": 37.0, "niveau": "URGENT", "causes": ["visage_couvert"]},
    ]
    evs_out, inj_out = attach_event_delays(events, injected)
    assert evs_out[0]["delai_depuis_injection_sec"] == 7.0
    assert evs_out[1]["delai_depuis_injection_sec"] == 20.0
    assert evs_out[2]["delai_depuis_injection_sec"] == 7.0

    assert inj_out[0]["detected"] is True and inj_out[0]["delay_first_alert_sec"] == 7.0 and inj_out[0]["delay_urgent_sec"] == 20.0
    assert inj_out[1]["detected"] is True and inj_out[1]["delay_first_alert_sec"] == 7.0
    assert inj_out[2]["detected"] is False and inj_out[2]["missed"] is True and inj_out[2]["delay_first_alert_sec"] is None


def test_face_blur_reduces_laplacian_variance_by_at_least_80pct() -> None:
    rng = np.random.default_rng(7)
    # Image fortement texturee dans la zone visage
    frame = rng.integers(0, 256, size=(540, 960, 3), dtype=np.uint8)
    blurred, stats = apply_face_blur_and_measure(frame, [380, 170, 580, 370])
    assert stats is not None
    assert stats["lap_before"] > 100.0
    assert stats["drop_pct"] >= 80.0
    assert blurred.shape == frame.shape


def test_blur_box_fallback_and_summary() -> None:
    # 1. Boite detectee
    b1, src1 = resolve_blur_box_with_fallback([100, 100, 200, 200], None, 960, 540)
    assert src1 == "detected" and b1 == [100, 100, 200, 200]

    # 2. Pas de boite -> repli sur derniere boite connue elargie (+25% par cote)
    b2, src2 = resolve_blur_box_with_fallback(None, b1, 960, 540, enlarge_ratio=0.25)
    assert src2 == "fallback_last_box"
    assert b2 == [75, 75, 225, 225]

    # 3. Aucune boite precedente -> repli sur zone centrale (60%)
    b3, src3 = resolve_blur_box_with_fallback(None, None, 960, 540, central_frac=0.60)
    assert src3 == "fallback_central"
    assert b3 == [192, 108, 768, 432]

    # 4. Agregation blur_check (ignore les frames noires lap_before <= 1.0 dans min_laplacian_drop_pct)
    summary = summarize_blur_measurements([
        {"lap_before": 500.0, "lap_after": 10.0, "drop_pct": 98.0, "box_source": "detected"},
        {"lap_before": 400.0, "lap_after": 40.0, "drop_pct": 90.0, "box_source": "fallback_last_box"},
        {"lap_before": 0.0, "lap_after": 0.0, "drop_pct": 100.0, "box_source": "fallback_central"},
    ])
    assert summary["n_frames_total"] == 3
    assert summary["n_frames_detected_box"] == 1
    assert summary["fallback_frames"] == 2
    assert summary["fallback_last_box_frames"] == 1
    assert summary["fallback_central_frames"] == 1
    assert summary["fallback_non_black_frames"] == 1
    assert summary["n_frames_laplacian_measured"] == 2
    assert summary["min_laplacian_drop_pct"] == 90.0
    assert summary["below_80pct_count"] == 0
