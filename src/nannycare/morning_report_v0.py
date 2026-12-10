"""Generateur pur du rapport matinal local (Markdown, zero image) a partir du journal de nuit v1."""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Mapping, Sequence

import numpy as np


def _fmt_clock(ts_sec: float, start_clock: str = "22:00:00") -> str:
    """Formate un horodatage relatif en secondes en heure lisible + offset (+MMmSSs)."""
    base = datetime.strptime(start_clock, "%H:%M:%S")
    dt = base + timedelta(seconds=float(ts_sec))
    mins, secs = divmod(int(round(ts_sec)), 60)
    return f"{dt.strftime('%H:%M:%S')} (`+{mins:02d}m{secs:02d}s`)"


def _fmt_dur(sec: float) -> str:
    s = max(0, int(round(sec)))
    h, rem = divmod(s, 3600)
    m, r = divmod(rem, 60)
    if h > 0:
        return f"{h} h {m:02d} min {r:02d} s"
    return f"{m} min {r:02d} s"


def generate_morning_report_markdown(
    records: Sequence[Mapping[str, Any]],
    events: Sequence[Mapping[str, Any]],
    title: str = "Rapport matinal NANNYCARE (v0)",
    scenario_nature: str = "synthetique",
    start_clock: str = "22:00:00",
) -> str:
    """Genere le rapport matinal complet en Markdown local (aucune image)."""
    ordered = sorted(records, key=lambda r: float(r["timestamp"]))
    n_rec = len(ordered)
    if n_rec >= 2:
        t0 = float(ordered[0]["timestamp"])
        t1 = float(ordered[-1]["timestamp"])
        # Duree couverte = intervalle + pas nominal final (1 s)
        dts = [float(ordered[i]["timestamp"]) - float(ordered[i - 1]["timestamp"]) for i in range(1, n_rec)]
        med_dt = float(np.median([d for d in dts if d > 0])) if any(d > 0 for d in dts) else 1.0
        dur_sec = (t1 - t0) + med_dt
    elif n_rec == 1:
        med_dt = 1.0
        dur_sec = 1.0
    else:
        med_dt = 1.0
        dur_sec = 0.0

    # Validite par module
    p_valid_n = sum(1 for r in ordered if (r.get("posture") or {}).get("valid") is True)
    v_valid_n = sum(1 for r in ordered if (r.get("visage") or {}).get("valid") is True)
    r_valid_recs = [
        r for r in ordered
        if (r.get("respiration") or {}).get("valid") is True
        and (r.get("respiration") or {}).get("rate_bpm") is not None
    ]
    r_valid_n = len(r_valid_recs)

    p_valid_pct = (100.0 * p_valid_n / n_rec) if n_rec else 0.0
    v_valid_pct = (100.0 * v_valid_n / n_rec) if n_rec else 0.0
    r_valid_pct = (100.0 * r_valid_n / n_rec) if n_rec else 0.0

    # Temps passe par classe de posture (dos, ventre, autre = autre_assis + autre_debout)
    groups = {"dos": [], "ventre": [], "autre": []}
    for r in ordered:
        p = r.get("posture") or {}
        if p.get("valid") is not True:
            continue
        cls = str(p.get("classe", "inconnue"))
        conf = float(p.get("confiance", 0.0))
        if cls == "dos":
            groups["dos"].append(conf)
        elif cls == "ventre":
            groups["ventre"].append(conf)
        else:
            groups["autre"].append(conf)

    # Respiration : mediane sur fenetres valides uniquement
    resp_rates = [float(r["respiration"]["rate_bpm"]) for r in r_valid_recs]
    resp_med = float(np.median(resp_rates)) if resp_rates else None

    # Periodes SIGNAL_PERDU et temps invalide
    sig_lost_events = [e for e in events if e.get("niveau") == "SIGNAL_PERDU"]
    both_invalid_n = sum(
        1 for r in ordered
        if (r.get("posture") or {}).get("valid") is False
        and (r.get("visage") or {}).get("valid") is False
    )
    both_invalid_pct = (100.0 * both_invalid_n / n_rec) if n_rec else 0.0

    lines: list[str] = [
        f"# {title}",
        "",
        "> **AVERTISSEMENT FIXE** : **prototype académique, pas un dispositif médical, aucune interprétation clinique.**  ",
        f"> **Nature du journal** : `{scenario_nature}` (aucune image ni frame vidéo sauvegardée ; uniquement chiffres et horodatages).",
        "",
        "---",
        "",
        "## 1. Synthèse de la nuit et disponibilité par module",
        "",
        f"- **Durée analysée** : **{_fmt_dur(dur_sec)}** (`{dur_sec:.1f} s`, `{n_rec}` enregistrements).",
        f"- **Part du temps valide — Posture** : **`{p_valid_pct:.1f} %`** (`{p_valid_n}/{n_rec}`).",
        f"- **Part du temps valide — Visage** : **`{v_valid_pct:.1f} %`** (`{v_valid_n}/{n_rec}`).",
        f"- **Part du temps valide — Respiration** : **`{r_valid_pct:.1f} %`** (`{r_valid_n}/{n_rec}` enregistrements avec fenêtre respiratoire valide).",
        f"- **Alertes émises** : **`{len(events)}`** événement(s) au total (dont `{len(sig_lost_events)}` `SIGNAL_PERDU`).",
        "",
        "---",
        "",
        "## 2. Temps passé par classe de posture (fenêtres valides uniquement)",
        "",
        f"Part globale des fenêtres de posture valides : **`{p_valid_pct:.1f} %`** (`{p_valid_n}/{n_rec}`).",
        "",
        "| Classe de posture | Durée estimée | Part des fenêtres valides | Part de la nuit totale | Confiance moyenne |",
        "|---|---:|---:|---:|---:|",
    ]

    for label, key in (("Dos (`Supine`)", "dos"), ("Ventre (`Prone`)", "ventre"), ("Autre (`Sitting`/`Standing`)", "autre")):
        confs = groups[key]
        cnt = len(confs)
        sec_g = cnt * med_dt
        pct_val = (100.0 * cnt / p_valid_n) if p_valid_n else 0.0
        pct_tot = (100.0 * cnt / n_rec) if n_rec else 0.0
        c_mean = f"{float(np.mean(confs)):.3f}" if confs else "n/a"
        lines.append(f"| {label} | {_fmt_dur(sec_g)} (`{sec_g:.0f} s`) | `{pct_val:.1f} %` | `{pct_tot:.1f} %` | `{c_mean}` |")

    lines += [
        "",
        "---",
        "",
        "## 3. Liste des alertes et événements techniques",
        "",
    ]
    if not events:
        lines.append("_Aucun événement d'alerte émis durant cette séquence._")
    else:
        lines += [
            "| Heure (offset) | Niveau | Cause(s) | Durée d'alerte | Persistance au déclenchement | Info respiration (si valide) |",
            "|---|---|---|---:|---:|---:|",
        ]
        for ev in events:
            t_str = _fmt_clock(float(ev["timestamp"]), start_clock=start_clock)
            lvl = str(ev["niveau"])
            causes = ", ".join(ev.get("causes") or [])
            dur_ev = f"{float(ev.get('duree_alerte_sec', 0.0)):.1f} s"
            pers = f"{float(ev.get('duree_persistance_sec', 0.0)):.1f} s"
            r_info = ev.get("respiration_rate_bpm_info")
            r_str = f"{float(r_info):.1f} resp/min" if r_info is not None else "—"
            lines.append(f"| {t_str} | **`{lvl}`** | `{causes}` | `{dur_ev}` | `{pers}` | {r_str} |")

    lines += [
        "",
        "---",
        "",
        "## 4. Fréquence respiratoire",
        "",
        "> **Statut** : **signal secondaire, non validé cliniquement** (30 s d'historique requis, ne déclenche jamais d'alerte seul).",
        "",
        f"- **Couverture (part des enregistrements avec fenêtre valide)** : **`{r_valid_pct:.1f} %`** (`{r_valid_n}/{n_rec}`).",
        (
            f"- **Fréquence respiratoire médiane (sur fenêtres valides uniquement)** : **`{resp_med:.1f}` resp/min**."
            if resp_med is not None
            else "- **Fréquence respiratoire médiane** : **non disponible** (aucune fenêtre respiratoire valide)."
        ),
        "",
        "---",
        "",
        "## 5. Non mesuré ou non fiable",
        "",
        "Les éléments suivants ne sont **pas mesurés** ou sont **non fiables** dans cette version v0/v1 et ne doivent donner lieu à aucune interprétation :",
        "",
        "- **Posture « côté »** : **non mesurée** (`kpts_ckpt.pth` ne possède que 4 classes : `Supine`, `Prone`, `Sitting`, `Standing`). Un nourrisson sur le côté est forcé dans l'une de ces 4 classes ; ne rien déduire de l'absence de « côté ».",
        "- **Expressions faciales** : **non mesurées** (aucun modèle d'expressions faciales validé pour nourrissons n'existe dans ce pipeline).",
        f"- **Respiration hors fenêtres valides** : **`{100.0 - r_valid_pct:.1f} %`** de la séquence (`{n_rec - r_valid_n}/{n_rec}` enregistrements) est sans estimation respiratoire valide (historique `< 30 s`, confiance insuffisante, mouvement hors bande ou repli).",
        f"- **Périodes `SIGNAL_PERDU` (posture ET visage invalides simultanément)** : **`{len(sig_lost_events)}` événement(s) `SIGNAL_PERDU`** ; au total `{both_invalid_n}/{n_rec}` enregistrements (`{both_invalid_pct:.1f} %`) avaient à la fois posture et visage invalides. **« Rien détecté » ne signifie pas « tout va bien ».**",
        "- **Visage couvert** : règle calibrée et vérifiée sur occlusions synthétiques uniquement, **non validée sur données réelles**.",
        "",
        "---",
        "",
        "_Rappel fixe : prototype académique, pas un dispositif médical, aucune interprétation clinique._",
        "",
    ]
    return "\n".join(lines)
