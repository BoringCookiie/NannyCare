# Pipeline de préparation en 8 étapes

Orchestration : `nannycare.pipeline.runner.run_full_pipeline(cfg, contract, stop_after=...)` (`scripts/run_pipeline.py`). Chaque étape écrit un rapport JSON dans `<processed_dir>/0X_*.json`. L'étape 7 bloque le pipeline si un contrôle échoue. Les deux archives **`AIR_125.zip` et `AIR_400.zip`** sont consommées conjointement en mode `air_real` (voir [`docs/audit_air125_air400.md`](audit_air125_air400.md)).

| # | Étape | Module | Rôle |
|---|---|---|---|
| 1 | Audit | `step1_audit` | découverte (modes `structured` / `air_real`), lisibilité MP4/HDF5, fps, résolution, fs du signal, modalité visuelle (IR / near-IR / RGB), masques |
| 2 | Nettoyage | `step2_cleaning` | rejet : vidéo ou HDF5 absent/illisible (dont `AIR_125` S06–S08 et les 20 MP4 orphelins d'`AIR_400` S02), durée < fenêtre, signal constant ou > 10 % NaN ; interpolation des trous courts ; ré-échantillonnage uniforme |
| 3 | Annotations | `step3_annotations` | grille commune `t_k = k/target_fps` ; alignement du signal HDF5 sur les frames (`np.interp`, filtre passe-bande 0,15–1,8 Hz, décalages `video_offset_sec` / `resp_offset_sec`) ; descripteurs de mouvement ; étiquettes (si disponibles) |
| 4 | Prétraitement | `step4_preprocessing` | décodage + masque + redimensionnement 224², cache `frames.npy`, **fenêtrage** (16 frames, stride 4), cibles par fenêtre dont référence respiratoire fine **`peaks_ibi`** (pics HDF5 → IBI), activité, dynamique |
| 5 | Partitions | `step5_splits` | train/val/test **par nourrisson** (seed fixe) avec **verrou anti-fuite** (`require_validated_subject_mapping`) |
| 6 | Compatibilité | `step6_compatibility` | chargeur + modèle + payload validés contre le contrat |
| 7 | Contrôles | `step7_controls` | fuite, alignement, bornes, masques, contrat, budget de latence |
| 8 | Documentation | `step8_documentation` | `reports*/pipeline_report.md` généré |

## Points spécifiques

- **Alignement** : le signal respiratoire (`10,0 Hz` mesuré pour `AIR_400`, `video_fps` exact pour `AIR_125`, `50 Hz` factice) et la vidéo sont rééchantillonnés sur la même grille 4 Hz ; chaque frame retient la frame source la plus proche (écart max ≤ ½ période source, vérifié et reporté).
- **Référence respiratoire (`peaks_ibi`)** : `detect_breath_peaks` extrait tous les pics sur le signal HDF5 complet (raffinement parabolique sub-échantillon), puis `window_resp_rate_from_peaks` calcule la moyenne pondérée par le temps des intervalles inter-respiratoires (IBI) actifs sur une fenêtre centrée (`12 s` en réel), avec détection des pauses (`> max_pause_sec`). Résolution continue **< 0,5 resp/min** (remplace la FFT 4 s qui avait une résolution grossière de 15 resp/min). `windows_manifest.csv` conserve `resp_rate_bpm` (contexte centré), `resp_rate_bpm_local` (4 s) et `resp_rate_bpm_clip` (médiane clip).
- **Fenêtrage** : `compute_window_bounds` ne produit que des fenêtres complètes `0 ≤ start < end ≤ N`.
- **Masques** : `multiply` (hors ROI = 0), `crop_bbox` (boîte englobante + marge), repli `full_frame` si masque absent/vide (tracé dans le rapport). `AIR_125` / `AIR_400` : aucun masque fourni → repli.
- **Anti-fuite & verrou de split** : on partitionne les **sujets**, jamais les fenêtres ; contrôle au niveau sujets et fenêtres. En réel, les IDs sont préfixés (`AIR125_S01`, `AIR400_S01`) et `configs/air400_real.yaml` active `require_validated_subject_mapping: true` (`subject_mapping_validated: false`) pour bloquer l'étape 5 tant que `subject_alias_map` n'est pas arbitré. Utiliser `--stop-after preprocessing` pour exécuter les étapes 1–4 sans split.
- **Étiquettes absentes** : `labels_available=false` ; la tâche « mouvement anormal » est désactivée (poids de perte 0) et ses métriques marquées `N/A`.

## Brancher les deux archives réelles (`AIR_125.zip` + `AIR_400.zip`)

1. `python scripts/extract_air_datasets.py --out data/air_raw` (extrait conjointement les deux zips en filtrant `__MACOSX`, `._*`, `vis_output`, etc. ; 100 % local).
2. `python scripts/run_pipeline.py --config configs/air400_real.yaml --stop-after preprocessing` (étapes 1–4 avant arbitrage des sujets).
3. Une fois `subject_alias_map` validé par l'équipe (`subject_mapping_validated: true`), lancer `run_pipeline.py` puis `train_and_evaluate.py` sur `configs/air400_real.yaml`.
