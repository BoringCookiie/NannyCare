"""Tests Etape 4 — Module alerts_v0, simulation_v0, rapport matinal et limite berceau vide statique."""
from __future__ import annotations

import pytest

from nannycare.alerts_v0 import (
    DEFAULT_ALERTS_CONFIG,
    evaluate_alerts,
    load_alerts_v0_config,
)
from nannycare.morning_report_v0 import generate_morning_report_markdown
from nannycare.simulation_v0 import compute_simulation_metrics

EXPECTED_ALERTS_YAML_SHA256 = "7f61eda778e4298d1e2a415fa7e1db7adf11c6aa4a6f6d9ef386186d02b1e724"


def _rec(
    t: float,
    p_cls: str = "dos",
    p_conf: float = 0.90,
    p_valid: bool = True,
    v_cov: bool = False,
    v_conf: float = 0.70,
    v_valid: bool = True,
    r_bpm: float | None = None,
    r_valid: bool = False,
) -> dict:
    return {
        "timestamp": float(t),
        "posture": {"classe": p_cls, "confiance": p_conf, "valid": p_valid},
        "visage": {"couvert": v_cov, "confiance": v_conf, "valid": v_valid},
        "respiration": {
            "rate_bpm": r_bpm,
            "confidence": 0.80 if r_valid else 0.0,
            "valid": r_valid,
            "fallback_used": not r_valid,
        },
    }


def test_alerts_config_yaml_sha256_and_loaded() -> None:
    cfg, sha = load_alerts_v0_config(DEFAULT_ALERTS_CONFIG)
    assert sha == EXPECTED_ALERTS_YAML_SHA256
    assert cfg["respiration_rule"]["can_trigger_alone"] is False
    assert cfg["prone_rule"]["min_confidence"] == pytest.approx(0.70)
    assert cfg["signal_lost_rule"]["min_duration_sec"] == pytest.approx(60.0)


def test_no_alert_on_isolated_or_intermittent_detections() -> None:
    # 1. Detection isolee ventre (1 s) et visage couvert (2 s)
    iso = [_rec(t, p_cls="ventre" if t == 5 else "dos", v_cov=(t in (12, 13))) for t in range(30)]
    assert evaluate_alerts(iso) == []

    # 2. Detection intermittente (5/10 s en alternance sur 40 s -> jamais >= 8/10 s)
    inter = [_rec(t, p_cls="ventre" if t % 2 == 0 else "dos", v_cov=(t % 2 == 1)) for t in range(40)]
    assert evaluate_alerts(inter) == []

    # 3. Ventre persistant mais confiance < 0.70 -> aucune alerte
    low_conf = [_rec(t, p_cls="ventre", p_conf=0.65) for t in range(30)]
    assert evaluate_alerts(low_conf) == []

    # 4. Respiration extreme seule -> JAMAIS d'alerte seule
    resp_only = [_rec(t, r_bpm=88.0, r_valid=True) for t in range(60)]
    assert evaluate_alerts(resp_only) == []


def test_persistent_prone_and_covered_face_trigger_and_attach_respiration() -> None:
    # Ventre persistant 25 s + respiration valide 26.4 bpm -> ATTENTION a t=7s, URGENT a t=20s
    prone_recs = [_rec(t, p_cls="ventre", p_conf=0.85, r_bpm=26.4, r_valid=True) for t in range(25)]
    evs = evaluate_alerts(prone_recs)
    assert len(evs) == 2
    assert evs[0]["niveau"] == "ATTENTION"
    assert evs[0]["timestamp"] == 7.0
    assert evs[0]["causes"] == ["posture_ventre"]
    assert evs[0]["respiration_rate_bpm_info"] == 26.4
    assert evs[1]["niveau"] == "URGENT"
    assert evs[1]["timestamp"] == 20.0
    assert evs[1]["duree_persistance_sec"] == 20.0
    assert evs[1]["respiration_rate_bpm_info"] == 26.4

    # Visage couvert persistant 12 s -> URGENT a t=7s (sans respiration si invalid)
    cov_recs = [_rec(t, v_cov=True, v_valid=True, r_bpm=25.0, r_valid=False) for t in range(12)]
    evs_c = evaluate_alerts(cov_recs)
    assert len(evs_c) == 1
    assert evs_c[0]["niveau"] == "URGENT"
    assert evs_c[0]["timestamp"] == 7.0
    assert evs_c[0]["causes"] == ["visage_couvert"]
    assert evs_c[0]["valeurs_modules"]["respiration"]["rate_bpm"] is None


def test_signal_lost_on_invalid_sequence() -> None:
    # 55 s invalides -> pas de SIGNAL_PERDU
    short_inv = [_rec(t, p_valid=False, v_valid=False) for t in range(55)]
    assert evaluate_alerts(short_inv) == []

    # 65 s posture ET visage invalides -> SIGNAL_PERDU a t=60.0 s
    long_inv = [_rec(t, p_valid=False, v_valid=False) for t in range(65)]
    evs = evaluate_alerts(long_inv)
    assert len(evs) == 1
    assert evs[0]["niveau"] == "SIGNAL_PERDU"
    assert evs[0]["timestamp"] == 60.0
    assert evs[0]["causes"] == ["perte_signal_posture_et_visage"]
    assert evs[0]["duree_persistance_sec"] == 60.0


def test_static_empty_crib_60s_known_limit_triggers_alert() -> None:
    """Documente la limite connue : 60 s figes avec faux positif ventre >= 0,70 declenchent ATTENTION puis URGENT."""
    static_crib = [_rec(t, p_cls="ventre", p_conf=0.80, p_valid=True, v_valid=False) for t in range(60)]
    evs = evaluate_alerts(static_crib)
    levels = [e["niveau"] for e in evs]
    assert levels == ["ATTENTION", "URGENT"]
    assert evs[0]["timestamp"] == 7.0
    assert evs[1]["timestamp"] == 20.0


def test_morning_report_generated_on_synthetic_log() -> None:
    records = (
        [_rec(t, p_cls="dos", p_conf=0.92, r_bpm=24.0, r_valid=(t >= 30)) for t in range(40)]
        + [_rec(t, p_cls="ventre", p_conf=0.88, r_bpm=25.0, r_valid=True) for t in range(40, 65)]
        + [_rec(t, p_valid=False, v_valid=False) for t in range(65, 130)]
    )
    events = evaluate_alerts(records)
    md = generate_morning_report_markdown(records, events, scenario_nature="synthetique")
    assert "prototype académique, pas un dispositif médical, aucune interprétation clinique" in md
    assert "signal secondaire, non validé cliniquement" in md
    assert "Non mesuré ou non fiable" in md
    assert "Posture « côté »" in md
    assert "Expressions faciales" in md
    assert "SIGNAL_PERDU" in md
    assert "24.0" in md or "24.5" in md or "25.0" in md
    assert "![" not in md  # strictement aucune image


def test_simulation_metrics_computed_correctly() -> None:
    segments = [
        {"id": "s1_real", "kind": "normal_air_reel", "nature": "reel", "start_sec": 0.0, "end_sec": 1800.0, "injected_event": None},
        {"id": "s2_prone", "kind": "ventre_syrip_synthetique", "nature": "synthetique", "start_sec": 1800.0, "end_sec": 1830.0,
         "injected_event": {"cause": "posture_ventre", "expected_levels": ["ATTENTION", "URGENT"]}},
        {"id": "s3_cov_miss", "kind": "visage_couvert_infanface_synthetique", "nature": "synthetique", "start_sec": 1830.0, "end_sec": 1855.0,
         "injected_event": {"cause": "visage_couvert", "expected_levels": ["URGENT"]}},
        {"id": "s4_lost", "kind": "signal_perdu_synthetique", "nature": "synthetique", "start_sec": 1855.0, "end_sec": 1930.0,
         "injected_event": {"cause": "perte_signal_posture_et_visage", "expected_levels": ["SIGNAL_PERDU"]}},
    ]
    events = [
        # 1 fausse alerte dans les 30 min (0.5 h) reelles -> 2.0 alertes/heure
        {"timestamp": 600.0, "fin_timestamp": 612.0, "niveau": "ATTENTION", "causes": ["posture_ventre"]},
        # Detection ventre injecte : +7 s ATTENTION, +20 s URGENT
        {"timestamp": 1807.0, "fin_timestamp": 1820.0, "niveau": "ATTENTION", "causes": ["posture_ventre"]},
        {"timestamp": 1820.0, "fin_timestamp": 1830.0, "niveau": "URGENT", "causes": ["posture_ventre"]},
        # s3_cov_miss : aucun evenement -> manque !
        # s4_lost : SIGNAL_PERDU a +60 s
        {"timestamp": 1915.0, "fin_timestamp": 1930.0, "niveau": "SIGNAL_PERDU", "causes": ["perte_signal_posture_et_visage"]},
    ]
    m = compute_simulation_metrics(segments, events)
    assert m["summary_synthetic_injected"]["total_injected"] == 3
    assert m["summary_synthetic_injected"]["detected"] == 2
    assert m["summary_synthetic_injected"]["missed"] == 1
    assert m["injected_events"][0]["delai_premiere_alerte_sec"] == 7.0
    assert m["injected_events"][0]["delai_urgent_sec"] == 20.0
    assert m["injected_events"][1]["manque"] is True
    assert m["injected_events"][2]["delai_premiere_alerte_sec"] == 60.0
    assert m["summary_real_normal_segments"]["total_duration_hours"] == 0.5
    assert m["summary_real_normal_segments"]["alert_episodes_count"] == 1
    assert m["summary_real_normal_segments"]["alerts_per_hour_episodes"] == 2.0
    assert m["total_signal_lost_count"] == 1
