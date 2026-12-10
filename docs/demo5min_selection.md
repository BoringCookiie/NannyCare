# Sélection de la vidéo de démonstration 5 minutes — Phase 2 (écrite AVANT l'inférence complète)

> **Statut** : document rédigé **avant** l'inférence complète de 5 minutes.  
> **Mentions obligatoires (également affichées dans l'interface web)** :
> - **Séquence choisie parce que les modèles y produisent des sorties exploitables, non représentative.**
> - **Seuils de la respiration calibrés sur toutes les données AIR (pas un test indépendant ; l'estimation indépendante reste le LOGO imbriqué `ΔMAE −0,445 / −0,935`).**
> - **Les modèles de pose (`mobile_fidip.pth`) et de visage (`hrnet-r90jt.pth`) n'ont pas été entraînés sur AIR.**
> - **Aucune vidéo téléchargée sur Internet** : source exclusivement locale (`data/air_raw/AIR_125/` et `AIR_400/`).

---

## 1. Inspection de la structure locale et des modalités (`AIR_125` + `AIR_400`)

- **Dossiers `original_videos/` et `split_videos/`** : **absents** de `data/air_raw/` (les archives extraites ne contiennent que les clips numérotés de `~60 s` et leurs fichiers HDF5 associés).
- **Modalité RGB vs IR (`PyAV` / `OpenCV`, 15 dossiers sujets locaux)** :
  - `11` dossiers sont **100 % infrarouge (niveaux de gris)** : `AIR_125/S03`, `S04`, et `AIR_400/S01..S06`, `S08..S10` (écartés car le modèle de visage n'a pas été évalué en IR et donne `0/60` valide dans le scénario 1).
  - `4` dossiers contiennent des clips **RGB** (`1920×1080`, `15,0 fps` ou `10,0 fps`, tous dotés d'un fichier HDF5) permettant de former `10` séquences candidates contiguës de `5` clips (`300 s`, même dossier sujet, même cadence fps) :
    - `AIR_125/S01` : `001..005` (`15 fps`, `300,0 s`) et `007..011` (`15 fps`, `300,0 s`)
    - `AIR_125/S02` : `011..015` (`15 fps`, `300,0 s`)
    - `AIR_125/S05` : `001..005` (`15 fps`, `300,0 s`) et `015..019` (`10 fps`, `300,0 s`)
    - `AIR_400/S07` : `01..05`, `06..10`, `11..15`, `16..20`, `21..25` (`15 fps`, `~300,1 s` chacune).
- **Horodatages caméra dans les fichiers HDF5 (clé `filename`) et continuité** :
  - Dans `AIR_125/S01/001..005`, les noms caméra dans les HDF5 sont `nooie_20230116-095602@300000-3.mp4`, `-4.mp4`, puis `nooie_20230116-100102@300000-0.mp4`, `-1.mp4`, `-2.mp4` (`09:56:02 + 300 s = 10:01:02` : 5 tranches consécutives d'une minute entre `09:59:02` et `10:04:02`).
  - Toutefois, la différence pixel moyenne aux frontières inter-clips (`bound_MAD = 3,38–3,70`) est ~`2,8×` supérieure à l'écart intra-clip entre frames adjacentes (`within_MAD = 1,28`). **Par prudence méthodologique, les `4` frontières (`t = 60, 120, 180, 240 s`) sont traitées comme des coupures explicites** : marqueur de coupure dans le journal et l'interface, remise à zéro de la mémoire respiratoire à chaque coupure, **aucun fondu** susceptible de masquer une coupure.

---

## 2. Règle déterministe et résultats de la sonde 60 s (`seed = 42`)

- **Règle écrite avant l'inférence complète** : parmi les `10` séquences candidates RGB de `5` clips (`>= 300 s`, même dossier sujet, HDF5 présents), exécuter le pipeline v1 livré (`mobile_fidip.pth`, `flip=False`, `kpts_ckpt.pth`, `hrnet-r90jt.pth`) à `1 Hz` sur la première minute (`60 s`, `seed = 42`) ; retenir la séquence maximisant la part de secondes avec **`posture.valid == True` ET `visage.valid == True`** ; à égalité, départager par **ordre alphabétique du chemin** du premier clip.

| Rang | Séquence candidate RGB (`5 × 60 s`) | `posture.valid` ET `visage.valid` | `posture.valid` | `visage.valid` | Décision |
|---:|---|---:|---:|---:|---|
| **1** | **`AIR_125/S01/001..005`** (`15 fps`, `1920×1080`) | **`10/60 (16,67 %)`** | `48/60` | `10/60` | **RETENUE** |
| 2 | `AIR_125/S01/007..011` (`15 fps`, `1920×1080`) | `9/60 (15,00 %)` | `55/60` | `9/60` | Non retenue |
| 3 | `AIR_125/S05/015..019` (`10 fps`, `1920×1080`) | `7/60 (11,67 %)` | `24/60` | `7/60` | Non retenue |
| 4 | `AIR_125/S02/011..015` (`15 fps`, `1920×1080`) | `0/60 (0,00 %)` | `60/60` | `0/60` | Non retenue |
| 5 | `AIR_125/S05/001..005` (`15 fps`, `1920×1080`) | `0/60 (0,00 %)` | `60/60` | `0/60` | Non retenue |
| 6–10 | `AIR_400/S07/01..05` à `21..25` (`15 fps`, `1920×1080`) | `0/60 (0,00 %)` | `60/60` | `0/60` | Non retenues |

> **Constat honnête (critère d'arrêt respecté, aucun réglage)** : même sur le meilleur candidat RGB d'`AIR_125`/`AIR_400`, la détection visage en `full_frame` reste intermittente (`16,67 %` sur la sonde 60 s) en raison de la limite documentée D4 (ROI visage issue de la pose sans détecteur dédié). Ce comportement est conservé tel quel et affiché de façon transparente dans l'interface.

---

## 3. Chemins retenus et empreintes SHA-256 des entrées

| Rôle / tranche | Chemin d'entrée | Nom caméra (HDF5) | SHA-256 |
|---|---|---|---|
| Clip 1 (`0–60 s`) | `data/air_raw/AIR_125/S01/001.mp4` | `nooie_20230116-095602@300000-3.mp4` | `b06200f366db363084575a43c10dadd75d8efb825567c2c9b22338c8cf91dccf` |
| Clip 2 (`60–120 s`) | `data/air_raw/AIR_125/S01/002.mp4` | `nooie_20230116-095602@300000-4.mp4` | `bce89c496a0d052efd78b952c0a4de1e7f24ae61b6bfec0388835f54cfb1a476` |
| Clip 3 (`120–180 s`) | `data/air_raw/AIR_125/S01/003.mp4` | `nooie_20230116-100102@300000-0.mp4` | `c58733fda4054f54f73075a8f6e995229e2f67f669ac16a01d59fdddb20279f7` |
| Clip 4 (`180–240 s`) | `data/air_raw/AIR_125/S01/004.mp4` | `nooie_20230116-100102@300000-1.mp4` | `4f210725f8cc6b9aa8ac10ca4105afe2bc20eb6e9bf103652b55b60b5e4a7539` |
| Clip 5 (`240–300 s`) | `data/air_raw/AIR_125/S01/005.mp4` | `nooie_20230116-100102@300000-2.mp4` | `e99ff3fd6cabed56b819d41227bccc6c05f11cfb9f9c907a0d64b1eca1c12080` |
| HDF5 Clip 1 | `data/air_raw/AIR_125/S01/001.hdf5` | `15 Hz`, `900` éch. | `f584c5946507e4d812b8aa43fef9b39a9f86fd37d52101abd6ea5ff9f7c5463e` |
| HDF5 Clip 2 | `data/air_raw/AIR_125/S01/002.hdf5` | `15 Hz`, `900` éch. | `d505a50cf7a819643686e47ab9c4042fb91da6501af7b6c0e7869e2308388215` |
| HDF5 Clip 3 | `data/air_raw/AIR_125/S01/003.hdf5` | `15 Hz`, `900` éch. | `9f4919c0f7d7f6687a380a17d88dbc6864f216a244341312848b992bda6c0eb4` |
| HDF5 Clip 4 | `data/air_raw/AIR_125/S01/004.hdf5` | `15 Hz`, `900` éch. | `771f9d0bd9af75b1229c1a4ad092d73843632b0b0553abb27c5fa0eb527ed492` |
| HDF5 Clip 5 | `data/air_raw/AIR_125/S01/005.hdf5` | `15 Hz`, `900` éch. | `ab85c42c486023e3550c2450f2eb18c35026e95c40a8efb43785a420c680fc38` |
| Injection ventre | `data/syrip/SyRIP_Posture/SyRIP_Posture/images/validate100/test82.jpg` | SyRIP `validate100` `Prone` | `f990c50d14aba94c72dd8b0af35d55ee4743a4c6c8c9ba43f3174d6ad0fe0205` |
| Config respiration | `configs/respiration_v1.yaml` | Seuils v1 figés | `db548dfc95ab383f8670638f3d5d15a14e929803e39bde385f5463cad091b2eb` |
| Config alertes | `configs/alerts_v0.yaml` | Règles v0 figées | `7f61eda778e4298d1e2a415fa7e1db7adf11c6aa4a6f6d9ef386186d02b1e724` |

---

## 4. Structure étendue du journal JSON (`data/demo_5min/journal.json`, champs et types uniquement)

Le journal respecte le schéma de `docs/demo_assets_selection.md` et y ajoute les champs dédiés à la démonstration 5 minutes (aucun pixel stocké) :

```text
root: object
  meta: object
    scenario_id: string
    scenario_title: string
    selection_note: string
    render_mode: string
    interpolation_note: string          # Indique l'echantillonnage 5 Hz et l'interpolation client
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
    preview_window_sec: array[number, number] | null
    demo_config_sha256: string
    alerts_config_sha256: string
    respiration_config_sha256: string
    latency: object                     # Mesuree sur machine de developpement, NON cible embarquee
      note: string
      device: string
      pose_mean_ms: number
      pose_p95_ms: number
      posture_mean_ms: number
      face_mean_ms: number
      face_p95_ms: number
      frame_to_decision_mean_ms: number
      frame_to_decision_p95_ms: number
      respiration_window_mean_ms: number | null
      alerts_v0_total_ms: number
    limits_notice: array[string]
  chapters: array[object]
    id: string
    label: string
    start_sec: number
    end_sec: number
    simule: boolean
    kind: string
    description: string
  cuts: array[object]
    timestamp: number
    from_clip: string
    to_clip: string
    reason: string
    respiration_reset: boolean
  records: array[object]                # 1 Hz (posture, visage couvert, respiration, alertes)
    timestamp: number
    simule: boolean
    segment: string
    chapter_id: string
    pose_valid: boolean
    pose: object
      valid: boolean
      confidence: number
      keypoints_17: array[array[number, number, number]]   # 17 x [x_norm, y_norm, score] dans [0, 1]
    posture: object
      classe: string
      classe_checkpoint: string | null
      probabilites: object<string, number>
      confiance: number
      valid: boolean
    visage: object
      reperes_68: array[array[number, number]]             # 68 x [x_norm, y_norm] dans [0, 1]
      score_par_repere: array[number]
      couvert: boolean
      confiance: number
      valid: boolean
      mouth_open_ratio_exp: number | null                  # Experimental non valide sur nourrissons
      eye_open_ratio_exp: number | null                    # Experimental non valide sur nourrissons
    respiration: object
      rate_bpm: number | null
      confidence: number
      valid: boolean
      fallback_used: boolean
      status: string
      reason: string | null
  pose_5hz: array[object]               # 5 Hz pour superposition fluide (interpole par l'interface)
    timestamp: number
    valid: boolean
    confidence: number
    keypoints_17: array[array[number, number, number]]
  face_5hz: array[object]               # 5 Hz pour superposition fluide (interpole par l'interface)
    timestamp: number
    valid: boolean
    couvert: boolean
    reperes_68: array[array[number, number]]
    mouth_open_ratio_exp: number | null
    eye_open_ratio_exp: number | null
  motion_signal_4hz: array[object]      # Signal 1D filtre (PCA flux optique 4 Hz) de l'estimateur spectral
    timestamp: number
    value: number | null
    valid: boolean
  respiration_reference: object         # Reference HDF5 1 Hz (hors segments injectes)
    sample_hz: number
    note: string
    trace_1hz: array[object]
      timestamp: number
      waveform_norm: number | null
      ref_rate_bpm: number | null
  events: array[object]                 # Recalcules par alerts_v0 sur records (1 Hz)
    timestamp: number
    fin_timestamp: number
    duree_alerte_sec: number
    niveau: string
    causes: array[string]
    duree_persistance_sec: number
    delai_depuis_injection_sec: number | null
    linked_injection_segment: string | null
    non_injectee: boolean
    respiration_rate_bpm_info: number | null
    valeurs_modules: object
  injected_events: array[object]
    segment: string
    cause: string
    start_sec: number
    end_sec: number
    expected_levels: array[string]
    detected: boolean
    missed: boolean
    delay_first_alert_sec: number | null
    delay_urgent_sec: number | null
```
