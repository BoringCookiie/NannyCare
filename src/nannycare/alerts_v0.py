"""Module d'alerte minimale v0 (fonction pure : liste de records interfaces_v1 -> evenements).

Principes et limites explicites :
- Version minimale compatible avec le futur module de fusion complet de l'equipe (la fusion
  complete reste du ressort du module de fusion de l'equipe).
- Tous les seuils et fenetres sont lus depuis `configs/alerts_v0.yaml` (jamais codes en dur) ;
  les valeurs par defaut sont des choix de conception arbitraires, non optimises, a valider
  avec l'equipe et l'encadrant.
- Aucune image n'est stockee ni emise dans les evenements (uniquement des chiffres et horodatages).
- La classe « cote » n'existe pas dans `kpts_ckpt.pth` : aucune deduction ne doit etre faite
  a partir de son absence.
- Aucun modele d'expressions faciales n'est utilise ni revendique.
- La respiration est un signal secondaire (30 s d'historique requis) qui ne declenche JAMAIS seule :
  si `respiration.valid == True` et qu'une autre alerte est active, `rate_bpm` est ajoute comme
  information contextuelle uniquement.
- Perte de signal (`SIGNAL_PERDU`) : si posture ET visage sont invalides pendant la duree configuree,
  un evenement technique est emis — « rien detecte » ne signifie pas « tout va bien ».
"""
from __future__ import annotations

import hashlib
from collections import deque
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

from nannycare.config import PROJECT_ROOT

DEFAULT_ALERTS_CONFIG = PROJECT_ROOT / "configs" / "alerts_v0.yaml"

LEVEL_PRIORITY = {
    "NORMAL": 0,
    "SIGNAL_PERDU": 1,
    "ATTENTION": 2,
    "URGENT": 3,
}


def load_alerts_v0_config(config_path: str | Path = DEFAULT_ALERTS_CONFIG) -> tuple[dict[str, Any], str]:
    """Charge `configs/alerts_v0.yaml` et retourne `(config_dict, sha256_hex)`."""
    p = Path(config_path)
    if not p.is_file():
        raise FileNotFoundError(f"Configuration alerts_v0 introuvable : {p}")
    raw = p.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    cfg = yaml.safe_load(raw.decode("utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError(f"Configuration alerts_v0 invalide : {p}")
    return cfg, sha


def _is_prone_hit(rec: Mapping[str, Any], prone_cfg: Mapping[str, Any]) -> bool:
    p = rec.get("posture") or {}
    return bool(
        p.get("valid") is True
        and p.get("classe") == prone_cfg["target_class"]
        and float(p.get("confiance", 0.0)) >= float(prone_cfg["min_confidence"])
    )


def _is_covered_hit(rec: Mapping[str, Any]) -> bool:
    v = rec.get("visage") or {}
    return bool(v.get("valid") is True and v.get("couvert") is True)


def _is_signal_lost_hit(rec: Mapping[str, Any]) -> bool:
    p = rec.get("posture") or {}
    v = rec.get("visage") or {}
    return bool(p.get("valid") is False and v.get("valid") is False)


def _window_positive_sec(window: deque[tuple[float, float, bool]], now_ts: float, window_sec: float) -> tuple[float, float | None]:
    """Retourne `(duree_positive_dans_fenetre, timestamp_premier_positif_dans_fenetre)`."""
    cutoff = now_ts - window_sec
    while window and window[0][0] <= cutoff + 1e-9:
        window.popleft()
    pos_sec = 0.0
    first_pos_ts: float | None = None
    for ts, dt, hit in window:
        if hit:
            pos_sec += dt
            if first_pos_ts is None:
                first_pos_ts = ts
    return pos_sec, first_pos_ts


def _extract_module_values(
    rec: Mapping[str, Any],
    alert_is_non_technical: bool,
    resp_cfg: Mapping[str, Any],
) -> dict[str, Any]:
    """Extrait uniquement les valeurs numeriques/booleennes des modules (zero image)."""
    p = rec.get("posture") or {}
    v = rec.get("visage") or {}
    r = rec.get("respiration") or {}

    resp_valid = bool(r.get("valid") is True)
    attach_rate = bool(
        alert_is_non_technical
        and resp_cfg.get("attach_when_valid_and_alert_active", True)
        and resp_valid
        and r.get("rate_bpm") is not None
    )
    resp_val: dict[str, Any] = {
        "valid": resp_valid,
        "confidence": round(float(r.get("confidence", 0.0)), 4),
        "fallback_used": bool(r.get("fallback_used", True)),
        "rate_bpm": round(float(r["rate_bpm"]), 2) if attach_rate else None,
        "role": "signal_secondaire_informatif_uniquement",
    }
    return {
        "posture": {
            "classe": str(p.get("classe", "inconnue")),
            "confiance": round(float(p.get("confiance", 0.0)), 4),
            "valid": bool(p.get("valid") is True),
        },
        "visage": {
            "couvert": bool(v.get("couvert") is True),
            "confiance": round(float(v.get("confiance", 0.0)), 4),
            "valid": bool(v.get("valid") is True),
        },
        "respiration": resp_val,
    }


def evaluate_alerts_with_timeline(
    records: Sequence[Mapping[str, Any]],
    config_path: str | Path = DEFAULT_ALERTS_CONFIG,
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Fonction pure : evalue une sequence horodatee de records `interfaces_v1.md`.

    Retourne un dictionnaire contenant :
    - `config_sha256` : empreinte SHA-256 du YAML utilise (ou `None` si dict direct) ;
    - `states` : liste horodatee `{timestamp, niveau, causes}` par record ;
    - `events` : liste d'evenements d'alerte (`ATTENTION`, `URGENT`, `SIGNAL_PERDU`) sans image.
    """
    if config is None:
        cfg, cfg_sha = load_alerts_v0_config(config_path)
    else:
        cfg, cfg_sha = dict(config), None

    if not records:
        return {"config_sha256": cfg_sha, "states": [], "events": []}

    # Tri non destructif par timestamp croissant
    ordered = sorted(records, key=lambda r: float(r["timestamp"]))

    samp_cfg = cfg["sampling"]
    nominal_dt = float(samp_cfg["nominal_dt_sec"])
    max_dt = float(samp_cfg["max_dt_sec"])

    prone_cfg = cfg["prone_rule"]
    prone_win_sec = float(prone_cfg["window_sec"])
    prone_min_pos = float(prone_cfg["min_positive_sec"])
    prone_urgent_sec = float(prone_cfg["urgent_persistence_sec"])
    prone_cause = str(prone_cfg["cause_code"])

    cov_cfg = cfg["covered_face_rule"]
    cov_win_sec = float(cov_cfg["window_sec"])
    cov_min_pos = float(cov_cfg["min_positive_sec"])
    cov_cause = str(cov_cfg["cause_code"])

    resp_cfg = cfg["respiration_rule"]
    if resp_cfg.get("can_trigger_alone", False):
        raise ValueError("Interdiction de protocole : la respiration ne doit jamais declencher seule.")

    lost_cfg = cfg["signal_lost_rule"]
    lost_min_sec = float(lost_cfg["min_duration_sec"])
    lost_cause = str(lost_cfg["cause_code"])

    prone_win: deque[tuple[float, float, bool]] = deque()
    cov_win: deque[tuple[float, float, bool]] = deque()

    prone_episode_start: float | None = None
    cov_episode_start: float | None = None
    lost_episode_start: float | None = None

    prev_ts: float | None = None
    states: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []

    active_event: dict[str, Any] | None = None
    active_key: tuple[str, tuple[str, ...]] = ("NORMAL", ())

    for rec in ordered:
        ts = float(rec["timestamp"])
        if prev_ts is None:
            dt = nominal_dt
        else:
            raw_dt = ts - prev_ts
            dt = min(max(raw_dt, 0.0), max_dt) if raw_dt > 0.0 else nominal_dt
        prev_ts = ts

        # 1. Regle ventre
        p_hit = _is_prone_hit(rec, prone_cfg)
        prone_win.append((ts, dt, p_hit))
        p_pos_sec, p_first_ts = _window_positive_sec(prone_win, ts, prone_win_sec)
        prone_active = p_pos_sec >= (prone_min_pos - 1e-9)
        if prone_active:
            if prone_episode_start is None:
                prone_episode_start = p_first_ts if p_first_ts is not None else ts
            prone_persist = max(0.0, ts - prone_episode_start)
        else:
            prone_episode_start = None
            prone_persist = 0.0

        # 2. Regle visage couvert
        c_hit = _is_covered_hit(rec)
        cov_win.append((ts, dt, c_hit))
        c_pos_sec, c_first_ts = _window_positive_sec(cov_win, ts, cov_win_sec)
        cov_active = c_pos_sec >= (cov_min_pos - 1e-9)
        if cov_active:
            if cov_episode_start is None:
                cov_episode_start = c_first_ts if c_first_ts is not None else ts
            cov_persist = max(0.0, ts - cov_episode_start)
        else:
            cov_episode_start = None
            cov_persist = 0.0

        # 3. Regle perte de signal (alerte technique : posture ET visage invalides)
        l_hit = _is_signal_lost_hit(rec)
        if l_hit:
            if lost_episode_start is None:
                lost_episode_start = ts
            lost_persist = max(0.0, ts - lost_episode_start)
            lost_active = lost_persist >= (lost_min_sec - 1e-9)
        else:
            lost_episode_start = None
            lost_persist = 0.0
            lost_active = False

        # 4. Combinaison d'etat (la respiration ne declenche JAMAIS seule)
        causes: list[str] = []
        level = "NORMAL"
        persist_sec = 0.0

        if prone_active:
            causes.append(prone_cause)
            p_lvl = str(prone_cfg["urgent_level"]) if prone_persist >= (prone_urgent_sec - 1e-9) else str(prone_cfg["attention_level"])
            if LEVEL_PRIORITY[p_lvl] > LEVEL_PRIORITY[level]:
                level = p_lvl
            persist_sec = max(persist_sec, prone_persist)

        if cov_active:
            causes.append(cov_cause)
            c_lvl = str(cov_cfg["level"])
            if LEVEL_PRIORITY[c_lvl] > LEVEL_PRIORITY[level]:
                level = c_lvl
            persist_sec = max(persist_sec, cov_persist)

        if level == "NORMAL" and lost_active:
            causes.append(lost_cause)
            level = str(lost_cfg["level"])
            persist_sec = lost_persist

        causes_tuple = tuple(causes)
        states.append({
            "timestamp": round(ts, 3),
            "niveau": level,
            "causes": list(causes_tuple),
            "duree_persistance_sec": round(persist_sec, 3),
        })

        key = (level, causes_tuple)
        if key != active_key:
            # Cloturer l'evenement precedent s'il etait actif
            if active_event is not None:
                active_event["fin_timestamp"] = round(ts, 3)
                active_event["duree_alerte_sec"] = round(max(0.0, ts - float(active_event["timestamp"])), 3)
                active_event = None

            if level != "NORMAL":
                non_tech = level in ("ATTENTION", "URGENT")
                mod_vals = _extract_module_values(rec, alert_is_non_technical=non_tech, resp_cfg=resp_cfg)
                ev: dict[str, Any] = {
                    "timestamp": round(ts, 3),
                    "fin_timestamp": round(ts, 3),
                    "duree_alerte_sec": 0.0,
                    "niveau": level,
                    "causes": list(causes_tuple),
                    "duree_persistance_sec": round(persist_sec, 3),
                    "valeurs_modules": mod_vals,
                }
                if mod_vals["respiration"]["rate_bpm"] is not None:
                    ev["respiration_rate_bpm_info"] = mod_vals["respiration"]["rate_bpm"]
                if level == "SIGNAL_PERDU":
                    ev["note_technique"] = (
                        "Posture et visage simultanement invalides ; « rien detecte » ne signifie pas « tout va bien »."
                    )
                events.append(ev)
                active_event = ev
            active_key = key
        elif active_event is not None:
            # Mettre a jour la fin d'episode tant que le meme niveau/cause reste actif
            active_event["fin_timestamp"] = round(ts, 3)
            active_event["duree_alerte_sec"] = round(max(0.0, ts - float(active_event["timestamp"])), 3)
            # Si la respiration devient valide pendant l'alerte active (et non encore renseignee), l'ajouter en info
            if active_event["niveau"] in ("ATTENTION", "URGENT"):
                r = rec.get("respiration") or {}
                if r.get("valid") is True and r.get("rate_bpm") is not None and "respiration_rate_bpm_info" not in active_event:
                    rate_v = round(float(r["rate_bpm"]), 2)
                    active_event["respiration_rate_bpm_info"] = rate_v
                    active_event["valeurs_modules"]["respiration"]["rate_bpm"] = rate_v
                    active_event["valeurs_modules"]["respiration"]["valid"] = True
                    active_event["valeurs_modules"]["respiration"]["confidence"] = round(float(r.get("confidence", 0.0)), 4)
                    active_event["valeurs_modules"]["respiration"]["fallback_used"] = bool(r.get("fallback_used", False))

    return {
        "config_sha256": cfg_sha,
        "states": states,
        "events": events,
    }


def evaluate_alerts(
    records: Sequence[Mapping[str, Any]],
    config_path: str | Path = DEFAULT_ALERTS_CONFIG,
    config: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Fonction pure principale : liste de records `interfaces_v1.md` -> liste d'evenements d'alerte."""
    return evaluate_alerts_with_timeline(records, config_path=config_path, config=config)["events"]
