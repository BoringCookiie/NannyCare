"""Tests unitaires et d'integration pour l'adaptateur Pole 3 AIR-400 DeepPhys."""
from __future__ import annotations

import numpy as np
import pytest

from nannycare.config import load_contract
from nannycare.contract import validate_pole3_payload
from nannycare.models.air400_deepphys import (
    DEFAULT_BODY_DETECTOR,
    DEFAULT_CHECKPOINT,
    DEFAULT_CONTRACT_PATH,
    DEFAULT_FACE_DETECTOR,
    Air400DeepPhysAdapter,
    _compute_spectral_rr_and_confidence,
)


def test_spectral_rr_and_confidence_on_clean_sinusoid() -> None:
    fs = 10.0
    t = np.arange(0, 30.0, 1.0 / fs)
    sig = np.sin(2.0 * np.pi * (24.0 / 60.0) * t)
    bpm, conf = _compute_spectral_rr_and_confidence(sig, fs=fs, band_hz=(0.30, 1.00))
    assert abs(bpm - 24.0) < 0.5
    assert conf > 0.85


def test_adapter_synthetic_frames_and_pole3_contract() -> None:
    """Verifie le pipeline sans telechargement de poids (ROI externe + Farneback + contrat Pole 3)."""
    rng = np.random.default_rng(42)
    frames = rng.integers(0, 255, size=(60, 180, 320, 3), dtype=np.uint8)
    adapter = Air400DeepPhysAdapter(
        checkpoint_path=None,
        body_detector_path=None,
        face_detector_path=None,
        of_method="farneback",
        device="cpu",
        load_detectors=False,
    )
    out = adapter.predict_frames(
        frames_rgb=frames,
        fps=10.0,
        recording_id="synth_001",
        subject_id="SYNTH_S01",
        window_sec=4.0,
        stride_sec=1.0,
        external_roi_box=(40, 20, 200, 140),
    )
    assert out["roi_source"] == "external_pose_roi"
    assert len(out["pole3_payloads"]) >= 1
    contract = load_contract(DEFAULT_CONTRACT_PATH)
    for payload in out["pole3_payloads"]:
        assert validate_pole3_payload(payload, contract) == []
        assert payload["alert_trigger"] is False
        assert 0.0 <= payload["resp_confidence"] <= 1.0


@pytest.mark.skipif(
    not (DEFAULT_CHECKPOINT.is_file() and DEFAULT_BODY_DETECTOR.is_file()),
    reason="Poids officiels AIR-400 non telecharges localement",
)
def test_adapter_pretrained_checkpoint_loads_and_runs() -> None:
    rng = np.random.default_rng(7)
    frames = rng.integers(0, 255, size=(40, 180, 320, 3), dtype=np.uint8)
    adapter = Air400DeepPhysAdapter(
        checkpoint_path=DEFAULT_CHECKPOINT,
        body_detector_path=DEFAULT_BODY_DETECTOR,
        face_detector_path=DEFAULT_FACE_DETECTOR,
        of_method="deep",
    )
    out = adapter.predict_frames(
        frames_rgb=frames,
        fps=10.0,
        recording_id="ckpt_check",
        subject_id="TEST_S01",
        window_sec=4.0,
        stride_sec=2.0,
        external_roi_box=(60, 30, 180, 120),
    )
    assert np.isfinite(out["resp_rate_bpm"])
    assert len(out["pole3_payloads"]) >= 1
    contract = load_contract(DEFAULT_CONTRACT_PATH)
    assert validate_pole3_payload(out["pole3_payloads"][0], contract) == []
