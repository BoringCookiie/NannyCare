# Contrat d'interface Vidéo — Pôle 3 (version 1.0 — validé)

> **Statut : VALIDÉ v1.0.0 (référence figée pour les 4 pôles).** Source machine-readable : [`configs/interface_contract_v0.yaml`](../configs/interface_contract_v0.yaml). Audit complet des archives réelles : [`docs/audit_air125_air400.md`](audit_air125_air400.md).

## 1. Flux partagé

```mermaid
flowchart LR
    CAM[Caméra RGB/IR] -->|frames + timestamp_sec| STREAM[(Flux vidéo horodaté)]
    STREAM --> P1[Pôle 1]
    STREAM --> P2[Pôle 2]
    STREAM --> P3["Pôle 3 : fenêtrage 4 s / stride 1 s → MobileNetV3-Small + GRU"]
    STREAM --> P4[Pôle 4]
    P3 -->|payload JSON par fenêtre| ALERT[Alerte < 2 s / bilan matinal]
```

Timestamps en secondes, monotones, origine = premier frame (horloge locale caméra). Champs requis par frame : `recording_id`, `subject_id`, `frame_index`, `timestamp_sec`.

## 2. Paramètres proposés (à valider)

| Élément | Valeur v0 | Justification |
|---|---|---|
| Fréquence cible `target_fps` | **4 Hz** | Nyquist 2 Hz = 120 resp/min ≫ plage nourrisson ; coût CPU faible |
| Fenêtre `window_sec` | **4 s = 16 frames** | 2 à 4 cycles respiratoires par fenêtre |
| Pas `stride_sec` | **1 s = 4 frames** | 1 mise à jour/s, compatible alerte < 2 s |
| Résolution d'entrée | **224 × 224** (H, W) | entrée native MobileNetV3-Small ; paramétrable |
| Modalité | **`ir`** (1 canal luminance) ; `rgb` (3) ; `rgb_ir` (4) | surveillance nocturne ; les vidéos RGB (`AIR_125` S01/S05, `AIR_400` S07) sont converties en luminance |
| Tenseur d'entrée | `float32 (B, T, C, H, W)` | normalisé (IR : 0.5/0.5 ; RGB : ImageNet) |
| Masque ROI | optionnel ; `multiply` \| `crop_bbox` ; repli `full_frame` | aucun masque fourni dans `AIR_125` / `AIR_400` |

Cibles par fenêtre : `motion_label` (int64, schéma TBD), `motion_dynamics` `(B,3)` = [amplitude, vitesse, déplacement de trajectoire], `resp_rate_bpm` (resp/min, plage valide **[10, 90]**, calculée par **pics HDF5 → intervalles inter-respiratoires `peaks_ibi`**, résolution continue < 0,5 resp/min, et non par FFT sur 4 s), `resp_rate_valid`, `resp_activity` ∈ {0,1}, `resp_signal` `(B,T)` (signal de référence aligné frame à frame).

Sorties du modèle : `motion_logits (B,2)`, `motion_dynamics (B,3)`, `resp_rate_bpm (B,)`, `resp_activity_logit (B,)`, `resp_waveform (B,T)`.

## 3. Message Pôle 3 (par fenêtre)

Clés obligatoires : `contract_version`, `recording_id`, `subject_id`, `window_start_sec`, `window_end_sec`, `abnormal_motion_prob`, `abnormal_motion_label`, `motion_metrics{amplitude,velocity,trajectory_disp}`, `resp_rate_bpm`, `resp_activity_prob`, `alert_trigger`, `alert_reasons`, `inference_latency_ms`.
Les règles d'alerte (`alert_rules`) sont des **placeholders techniques, non cliniques**.

## 4. Budget de latence

Délai pire cas = `stride_sec` + latence d'inférence p95 < **2000 ms**. Objectif d'inférence : < 200 ms par fenêtre (CPU).

## 5. Décisions actées (v1.0) & paramètres mesurés sur `AIR_125` + `AIR_400`

| Paramètre / Décision | Statut v1.0 | Constat / Décision actée |
|---|---|---|
| Contrat d'interface Vidéo | **validé v1.0.0** | 4 Hz, fenêtre 4 s (16 frames), stride 1 s (4 frames), `224×224`, modalité `ir` 1 canal, budget alerte < 2 s |
| Fréquence d'images | **mesuré** | `AIR_400` : 10 fps (S07 : 15) ; `AIR_125` : 15 ou 10 fps (mixte dans S01/S02/S05) |
| Résolution | **mesuré** | `1080 × 1920` |
| Clés HDF5 | **mesuré** | `respiration` (+ `filename` ; + `impulse` pour `AIR_125`) ; pas de timestamps |
| Fréquence du signal respiratoire | **mesuré / prouvé** | `AIR_400` = **10,000 Hz** exact (275/275 à 600 éch. ; pics = CSV VIA à `floor(t*10)`) ; `AIR_125` = **fps vidéo** (99/99 : `n_éch == n_frames`) |
| Modalité | **mesuré** | `AIR_400` : IR (S07 RGB) ; `AIR_125` : RGB (S01, S05) ou quasi-IR ; **1 MP4 par enregistrement** |
| Regroupement des sessions par nourrisson | **arbitré (conservateur)** | 15 dossiers locaux → **6 groupes sujets** (`subject_alias_map` validé dans `air400_real.yaml`, croisant dates `nooie_*`, VIA et corrélation visuelle ; révisable sur confirmation auteurs) |
| Étiquettes de mouvement anormal | **acté : N/A en v1** | Classification supervisée désactivée (`N/A`) en v1 ; évaluation centrée sur respiration (`peaks_ibi`, activité) + dynamique non supervisée jusqu'à annotation clinique |
| Masques ROI | **acté : `full_frame` en v1** | Repli `full_frame` en v1 ; branchement prévu du masque/bbox d'un autre pôle (détection nourrisson) en v2 |
| Sujets sans MP4 (`AIR_125` S06–S08) | **acté : exclus en v1** | Exclus du périmètre v1 (liens YouTube uniquement) ; périmètre officiel v1 = **374 paires locales** (`15` dossiers → `6` groupes sujets) ; écart vs 18 sujets acté |
