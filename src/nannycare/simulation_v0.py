"""Metriques de simulation v0 (fonctions pures, testables unitairement sans modele ni video)."""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np


def compute_simulation_metrics(
    timeline_segments: Sequence[Mapping[str, Any]],
    events: Sequence[Mapping[str, Any]],
    tolerance_after_end_sec: float = 2.0,
) -> dict[str, Any]:
    """Calcule les metriques de simulation en distinguant segments reels et segments synthetiques.

    Parametres
    ----------
    timeline_segments : liste de segments chronologiques avec
        `{id, kind, nature ("reel"|"synthetique"), start_sec, end_sec, injected_event}`
    events : liste d'evenements emis par `nannycare.alerts_v0.evaluate_alerts`
    """
    injected_results: list[dict[str, Any]] = []
    n_injected = 0
    n_detected = 0
    n_missed = 0

    for seg in timeline_segments:
        inj = seg.get("injected_event")
        if not inj:
            continue
        n_injected += 1
        s0 = float(seg["start_sec"])
        s1 = float(seg["end_sec"])
        cause = str(inj["cause"])
        expected_levels = list(inj.get("expected_levels", []))

        matching = [
            ev for ev in events
            if (s0 - 1e-6) <= float(ev["timestamp"]) <= (s1 + tolerance_after_end_sec)
            and cause in (ev.get("causes") or [])
        ]
        if matching:
            n_detected += 1
            first_ev = min(matching, key=lambda e: float(e["timestamp"]))
            delay_first = round(float(first_ev["timestamp"]) - s0, 3)
            urgent_matches = [ev for ev in matching if ev.get("niveau") == "URGENT"]
            delay_urgent = (
                round(min(float(ev["timestamp"]) for ev in urgent_matches) - s0, 3)
                if urgent_matches
                else None
            )
            levels_seen = sorted({str(ev["niveau"]) for ev in matching})
        else:
            n_missed += 1
            delay_first = None
            delay_urgent = None
            levels_seen = []

        injected_results.append({
            "segment_id": str(seg["id"]),
            "nature": str(seg.get("nature", "synthetique")),
            "source_ref": seg.get("source_ref"),
            "start_sec": round(s0, 3),
            "end_sec": round(s1, 3),
            "cause_injectee": cause,
            "niveaux_attendus": expected_levels,
            "niveaux_observes": levels_seen,
            "detecte": bool(matching),
            "manque": not bool(matching),
            "delai_premiere_alerte_sec": delay_first,
            "delai_urgent_sec": delay_urgent,
        })

    # Separation stricte segments reels « normal » vs segments synthetiques
    real_normal_segs = [
        seg for seg in timeline_segments
        if seg.get("nature") == "reel" and not seg.get("injected_event")
    ]
    real_normal_dur_sec = sum(max(0.0, float(seg["end_sec"]) - float(seg["start_sec"])) for seg in real_normal_segs)
    real_normal_hours = real_normal_dur_sec / 3600.0

    def _in_any_segment(ts: float, segs: Sequence[Mapping[str, Any]]) -> bool:
        return any(float(s["start_sec"]) - 1e-6 <= ts < float(s["end_sec"]) - 1e-6 for s in segs)

    real_normal_alert_events = [
        ev for ev in events
        if ev.get("niveau") in ("ATTENTION", "URGENT") and _in_any_segment(float(ev["timestamp"]), real_normal_segs)
    ]
    real_normal_signal_lost = [
        ev for ev in events
        if ev.get("niveau") == "SIGNAL_PERDU" and _in_any_segment(float(ev["timestamp"]), real_normal_segs)
    ]

    # Compter aussi les episodes non-techniques distincts sur segments reels (eviter double-compte ATTENTION->URGENT)
    real_normal_episodes = 0
    last_end = -1e9
    for ev in sorted(real_normal_alert_events, key=lambda e: float(e["timestamp"])):
        t_start = float(ev["timestamp"])
        if t_start > last_end + 1.5:
            real_normal_episodes += 1
        last_end = max(last_end, float(ev.get("fin_timestamp", t_start)))

    total_signal_lost = sum(1 for ev in events if ev.get("niveau") == "SIGNAL_PERDU")
    synth_segs = [seg for seg in timeline_segments if seg.get("nature") == "synthetique"]
    synth_signal_lost = sum(
        1 for ev in events
        if ev.get("niveau") == "SIGNAL_PERDU" and _in_any_segment(float(ev["timestamp"]), synth_segs)
    )

    delays_first = [r["delai_premiere_alerte_sec"] for r in injected_results if r["delai_premiere_alerte_sec"] is not None]
    delays_urgent = [r["delai_urgent_sec"] for r in injected_results if r["delai_urgent_sec"] is not None]

    return {
        "injected_events": injected_results,
        "summary_synthetic_injected": {
            "total_injected": int(n_injected),
            "detected": int(n_detected),
            "missed": int(n_missed),
            "delay_first_alert_mean_sec": round(float(np.mean(delays_first)), 3) if delays_first else None,
            "delay_first_alert_max_sec": round(float(np.max(delays_first)), 3) if delays_first else None,
            "delay_urgent_mean_sec": round(float(np.mean(delays_urgent)), 3) if delays_urgent else None,
            "signal_lost_count_in_synthetic": int(synth_signal_lost),
        },
        "summary_real_normal_segments": {
            "n_segments": len(real_normal_segs),
            "total_duration_sec": round(real_normal_dur_sec, 3),
            "total_duration_hours": round(real_normal_hours, 4),
            "alert_events_count": len(real_normal_alert_events),
            "alert_episodes_count": int(real_normal_episodes),
            "alerts_per_hour_events": round(len(real_normal_alert_events) / real_normal_hours, 2) if real_normal_hours > 0 else None,
            "alerts_per_hour_episodes": round(real_normal_episodes / real_normal_hours, 2) if real_normal_hours > 0 else None,
            "signal_lost_count": len(real_normal_signal_lost),
        },
        "total_signal_lost_count": int(total_signal_lost),
    }
