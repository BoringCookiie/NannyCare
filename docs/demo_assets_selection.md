# Sélection des fichiers de démonstration (Écriture préalable à tout export)

> **Statut** : document rédigé **avant** l'export des vidéos et journaux dans `data/demo/`.  
> **Règles strictes** : aucun modèle, aucun seuil, aucune règle d'alerte modifié ; aucune nouvelle évaluation ; rien n'est dessiné dans les vidéos (l'interface web locale dessine les points, chiffres et alertes à partir des journaux JSON) ; tout reste local (`data/demo/` est exclu de Git via `.gitignore`).

---

## 1. Règles de sélection appliquées (déterministes, `seed = 42`)

### Scénario 1 — « Nuit calme, vrai clip »
- **Pool de candidats** : les `20` clips AIR réels distincts issus de la simulation existante ([`configs/scenarios_v0.yaml`](../configs/scenarios_v0.yaml), `8` clips) et de l'échantillon fixe de `12` clips ([`step2_air_sample12_per_clip.jsonl`](../artifacts_air/metrics/step2_air_sample12_per_clip.jsonl)).
- **Filtres d'exclusion** :
  1. Exclure tout clip déclenchant une alerte `alerts_v0` (notamment les `3` clips de l'échantillon de `12` : `data/air_raw/AIR_125/S03/011.mp4`, `data/air_raw/AIR_125/S05/009.mp4`, `data/air_raw/AIR_400/S10/20.mp4`, ainsi que `data/air_raw/AIR_400/S03/1.mp4` qui a déclenché dans la simulation — aucun n'est classé après relecture humaine).
  2. Exiger une durée exploitable de `45` à `60 s` (les clips `AIR_400` de `~60,8–61,0 s` sont exportés sur `60,0 s` exactes).
- **Critère de choix** : retenir le clip à `0` alerte ayant le **plus grand nombre de fenêtres respiratoires valides** (`old_band_fb_smooth3`, seuils `configs/respiration_v1.yaml`). **Ex æquo : ordre alphabétique du chemin relatif.**
- **Résultat déterministe** : deux clips à `0` alerte obtiennent le maximum de **`7/7`** fenêtres respiratoires valides :
  1. **`data/air_raw/AIR_400/S02/1.mp4`** (`7/7` valides, `0` alerte vérifié sur les `60 s` complètes, durée brute `61,0 s` → export `60,0 s`) — **RETENU** par ordre alphabétique (`1.mp4 < 26.mp4`).
  2. `data/air_raw/AIR_400/S02/26.mp4` (`7/7` valides, `0` alerte, durée brute `60,8 s`).
  *(Autres candidats à `0` alerte : `AIR_400/S05/24.mp4` `6/7` ; `AIR_125/S02/001.mp4`, `AIR_125/S05/001.mp4`, `AIR_400/S08/18.mp4` `5/7` ; `AIR_400/S06/28.mp4` `1/7` ; 9 autres clips à `0/7`.)*

### Scénario 2 — « Événements simulés » (`simule = true` pour tout le scénario)
Reprise telle quelle, dans l'ordre imposé, des segments existants de [`step2_simulated_night_log.json`](../artifacts_air/metrics/step2_simulated_night_log.json) (`seed = 42`, `noise_sigma = 2,0`) :
1. **`seg_a_ventre`** (`30 s`) : premier segment `SyRIP validate100` `Prone` de la simulation → `data/syrip/SyRIP_Posture/SyRIP_Posture/images/validate100/test82.jpg`.
2. **`seg_b_visage_couvert_detecte`** (`25 s`) : occlusion synthétique détectée avec le nom de fichier le plus petit par ordre alphabétique (`google/google-36.png` < `youtube/youtube-37.png`) → `data/infanface/infanface-public/images/google/google-36.png` (style `dark_cloth`).
3. **`seg_c_visage_couvert_manque`** (`25 s`) : occlusion synthétique manquée conservée volontairement comme limite → `data/infanface/infanface-public/images/youtube/youtube-38.png` (style `light_blanket`).
4. **`seg_d_signal_perdu`** (`75 s`, maximum `75 s`) : frames noires synthétiques (déclenche `SIGNAL_PERDU` à `+60 s`, maintenu `15 s`).

---

## 2. Chemins retenus et empreintes SHA-256 des entrées

| Scénario | Rôle / segment | Chemin d'entrée | SHA-256 |
|---|---|---|---|
| Scénario 1 | Vidéo réelle calme (`seg_nuit_calme`, `60 s`) | `data/air_raw/AIR_400/S02/1.mp4` | `e08720fbb377c695feb9830126c5a3b4505f9286d2d3404c793abdee19ad53cb` |
| Scénario 1 | Référence respiratoire HDF5 (`10 Hz`) | `data/air_raw/AIR_400/S02/out/1.hdf5` | `e3464f27aec25c0c90fcff0021aa38b84d5d7919ad6c1da1df86ce4af17951db` |
| Scénario 2 | `(a)` Ventre synthétique (`seg_a_ventre`, `30 s`) | `data/syrip/SyRIP_Posture/SyRIP_Posture/images/validate100/test82.jpg` | `f990c50d14aba94c72dd8b0af35d55ee4743a4c6c8c9ba43f3174d6ad0fe0205` |
| Scénario 2 | `(b)` Visage couvert détecté (`seg_b_visage_couvert_detecte`, `25 s`) | `data/infanface/infanface-public/images/google/google-36.png` | `d14769fc138282cae285ac7876a23da1b5a68140a72a40fdd45f91fbf1b0492e` |
| Scénario 2 | `(c)` Visage couvert manqué (`seg_c_visage_couvert_manque`, `25 s`) | `data/infanface/infanface-public/images/youtube/youtube-38.png` | `4070bf3af14b184ba0cdaf7e3a73abe78e22b422a98e21ffe5b2c2e9178eaa47` |
| Scénario 2 | `(d)` Perte de signal (`seg_d_signal_perdu`, `75 s`) | *(généré en mémoire : frames noires synthétiques)* | `n/a` |
| Configs | Respiration v1 | `configs/respiration_v1.yaml` | `db548dfc95ab383f8670638f3d5d15a14e929803e39bde385f5463cad091b2eb` |
| Configs | Alertes v0 | `configs/alerts_v0.yaml` | `7f61eda778e4298d1e2a415fa7e1db7adf11c6aa4a6f6d9ef386186d02b1e724` |

---

## 3. Structure exacte du journal JSON (noms et types des champs uniquement, aucune valeur)

Chaque fichier `data/demo/scenario_1/journal.json` et `data/demo/scenario_2/journal.json` suit le schéma suivant (aucune image ni pixel stocké) :

```text
root: object
  meta: object
    scenario_id: string
    scenario_title: string
    selection_note: string              # Present dans Scenario 1 uniquement
    render_mode: string
    duration_sec: number
    fps: number
    resolution: array[integer, integer]
    blurred_video: boolean
    blur_check: object
      n_frames_total: integer
      n_frames_detected_box: integer
      fallback_frames: integer
      fallback_last_box_frames: integer
      fallback_central_frames: integer
      fallback_non_black_frames: integer
      n_frames_laplacian_measured: integer
      min_laplacian_drop_pct: number | null
      mean_laplacian_drop_pct: number | null
      below_80pct_count: integer
    preview_only: boolean
    alerts_config_sha256: string
    respiration_config_sha256: string
    latency_dev_machine_ms: object
      note: string
      frame_to_decision_mean_ms: number
      frame_to_decision_p95_ms: number
      alerts_v0_per_frame_ms: number
      full_chain_no_resp_mean_ms: number
      full_chain_with_resp_window_mean_ms: number
    limits_notice: array[string]
  records: array[object]              # 1 entree par seconde (1 Hz)
    timestamp: number
    simule: boolean
    segment: string
    pose_valid: boolean               # Validite pose separee de posture (evite dessin squelette invalide)
    pose: object
      valid: boolean
      confidence: number
      keypoints_17: array[array[number, number, number]]   # 17 elements [x_norm, y_norm, score], x_norm/y_norm dans [0, 1]
    posture: object
      classe: string
      classe_checkpoint: string | null
      probabilites: object<string, number>
      confiance: number
      valid: boolean
    visage: object
      reperes_68: array[array[number, number]]             # 68 elements [x_norm, y_norm] dans [0, 1]
      score_par_repere: array[number]                      # 68 flottants
      couvert: boolean
      confiance: number
      valid: boolean
    respiration: object
      rate_bpm: number | null
      confidence: number
      valid: boolean
      fallback_used: boolean
      status: string
      reason: string | null
  events: array[object]               # Recalcules par alerts_v0 sur records
    timestamp: number
    fin_timestamp: number
    duree_alerte_sec: number
    niveau: string
    causes: array[string]
    duree_persistance_sec: number
    delai_depuis_injection_sec: number | null              # Renseigne sur Scenario 2
    respiration_rate_bpm_info: number | null               # Optionnel (present si valide pendant alerte)
    valeurs_modules: object
      posture: object
        classe: string
        confiance: number
        valid: boolean
      visage: object
        couvert: boolean
        confiance: number
        valid: boolean
      respiration: object
        valid: boolean
        confidence: number
        fallback_used: boolean
        rate_bpm: number | null
        role: string
  injected_events: array[object]      # Present dans Scenario 2 uniquement
    segment: string
    cause: string
    start_sec: number
    end_sec: number
    expected_levels: array[string]
    detected: boolean
    missed: boolean
    delay_first_alert_sec: number | null
    delay_urgent_sec: number | null
  respiration_reference: object       # Present dans Scenario 1 uniquement
    source_hdf5_sha256: string
    sample_hz: number
    note: string
    trace_1hz: array[object]
      timestamp: number
      waveform_norm: number
      ref_rate_bpm: number | null
```
