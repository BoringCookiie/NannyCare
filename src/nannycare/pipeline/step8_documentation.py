"""Etape 8 - Documentation : rapport de pipeline genere automatiquement."""
from __future__ import annotations

import json

from ..config import reports_dir, save_json
from ..contract import spec_from_contract


def run_documentation(cfg: dict, contract: dict, reports: dict) -> dict:
    spec = spec_from_contract(contract)
    a, c, p, s, k = (reports[x] for x in ("audit", "cleaning", "preprocessing", "splits", "controls"))
    L = [
        "# Rapport du pipeline de preparation - Pole 3 (genere automatiquement)", "",
        f"- Dataset : **{cfg['dataset']['name']}** | contrat v{spec.version} | seed {cfg['seed']}", "",
        "## Resume des 8 etapes",
        f"1. **Audit** : {a['n_recordings']} enregistrements, {a['n_subjects']} sujets ; observe fps={a['observed']['video_fps']}, "
        f"resolution={a['observed']['video_resolution']}, fs resp={a['observed']['resp_fs_hz']} Hz ; "
        f"{a['n_unreadable_video']} videos illisibles, {a['n_hdf5_failed']} HDF5 en echec, {a['n_mask_missing']} masques absents.",
        f"2. **Nettoyage** : {c['n_accepted']} acceptes, {c['n_rejected']} rejetes, {c['n_signals_interpolated']} signaux interpoles.",
        f"3. **Annotations** : alignement du signal HDF5 sur la grille video a {spec.target_fps} Hz ; "
        f"{reports['annotations']['n_with_labels']} enregistrements avec etiquettes de mouvement (schema placeholder).",
        f"4. **Pretraitement** : fenetres {spec.window_frames} frames (stride {spec.stride_frames}), modalite {spec.modality}, "
        f"{list(spec.resolution)}, {p['n_windows']} fenetres ; fraction positive {p['positive_window_fraction']:.3f}.",
        f"5. **Partitions** (par nourrisson, seed {s['seed']}) : " + ", ".join(
            f"{n}={v['n_subjects']} sujets/{v['n_windows']} fenetres" for n, v in s["stats"].items()) + ".",
        f"6. **Compatibilite** : {'OK' if reports['compatibility']['passed'] else 'ECHEC'}.",
        f"7. **Controles** : {'TOUS REUSSIS' if k['all_passed'] else 'ECHEC'}.",
        "8. **Documentation** : ce rapport + `docs/`.", "",
        "## Controles", "| Controle | Statut |", "|---|---|",
        *[f"| {n} | {'PASS' if v['passed'] else 'FAIL'} |" for n, v in k["checks"].items()], "",
        f"Enregistrements en repli `full_frame` (masque absent/vide) : {k['mask_fallback_recordings'] or 'aucun'}", "",
        "## Partitions par sujet",
        *[f"- **{n}** : {', '.join(v)}" for n, v in s["subjects"].items()], "",
        "## Parametres encore TBD (non definis dans le descriptif, non inventes)",
        *[f"- `{n}`" for n in contract["tbd_air400_parameters"]], "",
        f"> Rapport genere pour le jeu de donnees : {cfg['dataset']['name']} (verifier s'il s'agit de donnees factices).",
    ]
    out = reports_dir(cfg)
    (out / "pipeline_report.md").write_text("\n".join(L), encoding="utf-8")
    summary = {"controls_passed": k["all_passed"], "n_windows": p["n_windows"], "splits": s["stats"]}
    save_json(summary, out / "pipeline_summary.json")
    return summary
