# Plan de nettoyage — Phase 0 (inventaire en lecture seule)

> **Date** : 2026-12-09  
> **Espace disque total actuel du dépôt local** : ~`13 538 Mo` (~`13,2 Go`), dont `8 831,6 Mo` de caches/échantillons régénérables et `358,3 Mo` de poids tiers hors chemin par défaut.  
> **Statut** : aucune suppression ni archivage n'a encore été exécuté, hormis les caches Python/pytest explicitement autorisés (section 4). **En attente d'accord explicite avant exécution.**

---

## 1. À GARDER (ne pas supprimer, ne pas déplacer)

| Chemin | Taille | Rôle | Régénérable | Décision proposée |
|---|---:|---|---|---|
| `data/air_raw/` | `2 725,11 Mo` | Vidéos et traces HDF5 brutes AIR-125 + AIR-400 (source de la démo 5 min et des évaluations) | Non (téléchargement externe) | **Garder** |
| `data/syrip/` | `941,47 Mo` | Jeu SyRIP (images `validate100/test82.jpg` utilisées par la simulation et la démo 5 min) | Non (téléchargement externe) | **Garder** |
| `data/infanface/` | `513,20 Mo` | Jeu InfAnFace (évaluation visage et segments simulés) | Non (téléchargement externe) | **Garder** |
| `data/demo/` (`scenario_1/` 60 s + `scenario_2/` 155 s) | `3,64 Mo` | Scénarios complets v0 **conservés comme secours** tant que la démo 5 min n'est pas validée *(les aperçus 10 s ont été écrasés lors de l'export complet)* | Oui (`export_demo_assets.py`) | **Garder** (secours) |
| `third_party/weights/mobile_fidip.pth` | `15,90 Mo` | Poids pose 2D FiDIP (chemin par défaut v1) | Oui (manifeste URL + SHA-256) | **Garder** |
| `third_party/Infant-Posture-Estimation/ckpts/2D_pose_based_model/kpts_ckpt.pth` | `0,06 Mo` | Poids classification posture 2D 4 classes (chemin par défaut v1) | Oui (manifeste URL + SHA-256) | **Garder** |
| `third_party/weights/hrnet-r90jt.pth` | `37,32 Mo` | Poids repères faciaux infantiles InfAnFace (chemin par défaut v1) | Oui (manifeste URL + SHA-256) | **Garder** |
| `third_party/` (dépôts épinglés : `air-400/`, `Infant-Facial-Landmark/`, `Infant-Pose-Estimation/`, `Infant-Posture-Estimation/`, hors poids optionnels listés en §3) | `~109,50 Mo` | Code source épinglé des 4 dépôts tiers (utilisé à l'inférence et pour la traçabilité des licences) | Oui (`git clone` au commit épinglé) | **Garder** |
| `configs/respiration_v1.yaml`, `configs/alerts_v0.yaml`, `configs/scenarios_v0.yaml`, `configs/third_party_manifest.json`, `configs/interface_contract_v0.yaml`, `configs/air400_real.yaml`, `configs/air400_real_sample.yaml`, `configs/default_dummy.yaml` | `0,03 Mo` | Configurations versionnées v1, manifeste SHA-256, et configs utilisées par `tests/` (`conftest.py`, `test_contract.py`, `test_air_real_loader.py`) | Non | **Garder** |
| `src/nannycare/` (hors `mobilenet_gru.py`, `training/`, `export/` listés en §2) | `~0,25 Mo` | Modules actifs v1 (`pipeline_v1.py`, `posture_fidip.py`, `face_infanface.py`, `respiration_v1.py`, `spectral_flow.py`, `alerts_v0.py`, `simulation_v0.py`, `morning_report_v0.py`, `demo_export_v0.py`, `signal_utils.py`, `data/`, `evaluation/`, `pipeline/`, `air400_deepphys.py` importé par `tests/`, `baseline_motion_resp.py` importé par `tests/`) | Non | **Garder** |
| `scripts/` actifs v1 et dépendances d'import : `_bootstrap.py`, `run_v1_pipeline.py`, `simulate_night.py`, `morning_report.py`, `export_demo_assets.py`, `register_third_party.py`, `extract_air_datasets.py`, `run_pipeline.py`, `eval_step1_posture.py`, `eval_step2_face.py`, `eval_step3_respiration.py`, `eval_lot1_respiration_equivalence.py`, `eval_lot2_lot3_posture_default.py`, `eval_step0_presence_guard_holdout.py`, `run_resp_rate_spectral_v2.py` | `~0,21 Mo` | Pipeline v1, alertes, simulation, export démo, manifeste et scripts d'évaluation v1 (noter que `eval_step1_posture.py`, `eval_step2_face.py` et `run_resp_rate_spectral_v2.py` sont importés directement par `simulate_night.py`, `export_demo_assets.py` et `eval_lot*`) | Non | **Garder** |
| `tests/` (12 fichiers actifs hors `test_pipeline_e2e.py`) | `~0,05 Mo` | Suite `pytest` active (`79` tests hors `test_pipeline_e2e.py`) | Non | **Garder** |
| `docs/` | `0,11 Mo` | Documentation complète (`etat_v1.md`, `audit_v1.md`, `interfaces_v1.md`, `demo_assets_selection.md`, etc.) | Non | **Garder** |
| `reports_air/` | `0,08 Mo` | Rapports d'évaluation et rapport matinal (`evaluation_report.md`, `logo_baseline_report.md`, `morning_report_sim_v0.md`, `pipeline_report.md`) | Non | **Garder** |
| `artifacts_air/metrics/` | `1,13 Mo` | Tous les JSON/CSV de métriques et de simulation (traçabilité et reproduction des chiffres) | Non (recalcul coûteux) | **Garder** |
| `.gitignore`, `pyproject.toml`, `README.md`, `requirements.txt` | `0,004 Mo` | Fichiers racine du projet | Non | **Garder** |

---

## 2. À ARCHIVER dans `archive/` (déplacement sans suppression)

Ces fichiers correspondent au réseau abandonné `MobileNetV3-Small + GRU`, aux anciens scripts d'évaluation remplacés et aux anciens prototypes/runs `dummy`/`sample`. Aucun script v1 actif ne les importe.

| Chemin | Taille | Rôle | Régénérable | Décision proposée |
|---|---:|---|---|---|
| `src/nannycare/models/mobilenet_gru.py` | `4,9 Ko` | Code du réseau `MobileNetV3-Small + GRU` (abandonné) | Non | **Archiver** → `archive/mobilenet_gru/` |
| `src/nannycare/training/` (`__init__.py`, `trainer.py`) | `4,7 Ko` | Boucle d'entraînement `MobileNetV3-Small + GRU` (abandonnée) | Non | **Archiver** → `archive/mobilenet_gru/training/` |
| `src/nannycare/export/` (`__init__.py`, `embedded.py`) | `5,6 Ko` | Export ONNX/TorchScript de `MobileNetV3-Small + GRU` (abandonné) | Non | **Archiver** → `archive/mobilenet_gru/export/` |
| `scripts/train_and_evaluate.py` | `1,5 Ko` | CLI d'entraînement `MobileNetV3-Small + GRU` (abandonnée) | Non | **Archiver** → `archive/mobilenet_gru/` |
| `scripts/run_e2e.py` | `1,2 Ko` | Ancien bout-en-bout sur données factices (`MobileNetV3-Small + GRU`) | Non | **Archiver** → `archive/mobilenet_gru/` |
| `scripts/run_v1_validity_checks.py` | `15,2 Ko` | Vérifications antérieures (importe `MobileNetV3GRU`), remplacées par `eval_lot1` et `tests/test_v1_modules_and_integrity.py` | Non | **Archiver** → `archive/scripts_replaced/` |
| `tests/test_pipeline_e2e.py` | `1,8 Ko` | Test E2E d'entraînement `MobileNetV3GRU` (importe `training.trainer` ; à archiver ensemble pour garder `pytest` 100 % vert) | Non | **Archiver** → `archive/mobilenet_gru/` |
| `configs/air400_template.yaml` | `1,8 Ko` | Ancien modèle de config template pour l'entraînement initial | Non | **Archiver** → `archive/configs/` |
| `scripts/diagnose_baseline.py` | `9,2 Ko` | Ancien diagnostic baseline 4 s (remplacé par `spectral_v2`) | Non | **Archiver** → `archive/scripts_replaced/` |
| `scripts/consolidate_diagnostic.py` | `15,0 Ko` | Consolidation diagnostic 374 clips de l'ancienne baseline 4 s | Non | **Archiver** → `archive/scripts_replaced/` |
| `scripts/run_logo_baseline.py` | `4,6 Ko` | Évaluation ancienne baseline 4 s (remplacée par `run_resp_rate_spectral_v2.py`) | Non | **Archiver** → `archive/scripts_replaced/` |
| `scripts/run_resp_rate_day1.py` | `12,3 Ko` | Prototype Jour 1 (fenêtre 20 s), remplacé par `spectral_v2` 30 s | Non | **Archiver** → `archive/scripts_replaced/` |
| `scripts/run_resp_rate_band_subharm.py` | `24,0 Ko` | Expérience v3 (bande adaptative + sous-harmonique) abandonnée après critère d'arrêt | Non | **Archiver** → `archive/scripts_replaced/` |
| `scripts/run_air400_deepphys_demo.py` | `4,6 Ko` | Prototype smoke-test DeepPhys hors chemin par défaut | Non | **Archiver** → `archive/scripts_replaced/` |
| `scripts/generate_dummy_data.py` | `0,4 Ko` | CLI de génération factice autonome (`tests/` importent directement `dummy_generator.py`) | Non | **Archiver** → `archive/scripts_replaced/` |
| `artifacts/` (`metrics/evaluation_metrics.json`, `train_history.json`) | `3,6 Ko` | Anciens résultats sur données factices `dummy` | Oui | **Archiver** → `archive/legacy_runs/artifacts_dummy/` |
| `artifacts_air_sample/` (`metrics/evaluation_metrics.json`, `train_history.json`) | `3,4 Ko` | Anciens résultats sur sous-échantillon `air_sample` | Oui | **Archiver** → `archive/legacy_runs/artifacts_air_sample/` |
| `reports/` (`evaluation_report.md`, `pipeline_report.md`, `pipeline_summary.json`) | `4,7 Ko` | Anciens rapports sur données factices `dummy` | Oui | **Archiver** → `archive/legacy_runs/reports_dummy/` |
| `reports_air_sample/` (`evaluation_report.md`, `pipeline_report.md`, `pipeline_summary.json`) | `4,8 Ko` | Anciens rapports sur sous-échantillon `air_sample` | Oui | **Archiver** → `archive/legacy_runs/reports_air_sample/` |

**Total à archiver** : `~123 Ko` (`0,12 Mo`), déplacé dans `archive/` sans perte d'historique.

---

## 3. À PROPOSER SEULEMENT (suppression soumise à accord explicite)

### 3A. Caches et données dérivées régénérables (`8 831,59 Mo` au total)

| Chemin | Taille | Rôle | Régénérable | Impact si supprimé | Décision proposée |
|---|---:|---|---|---|---|
| `data/processed_air/cache/` | `4 290,25 Mo` | Cache des frames 4 Hz prétraitées des 374 vidéos AIR | **Oui** (`scripts/run_pipeline.py --config configs/air400_real.yaml`) | Le test d'équivalence LOGO dans `test_v1_modules_and_integrity.py` passe en `skip` proprement ; n'affecte ni le pipeline v1 ni la démo 5 min | **Supprimer (proposé)** |
| `data/processed_air/optical_flow_112/` | `4 289,03 Mo` | Cache des flux optiques Farneback `112×112` (`.npy`) | **Oui** (`run_resp_rate_spectral_v2.py`) | Idem (`skip` propre du test LOGO) ; n'affecte pas l'inférence temps réel / hors ligne | **Supprimer (proposé)** |
| `data/processed_air/cleaned_hdf5/` + `aligned/` + `*.csv` + `0*_report.json` + `splits.json` | `16,85 Mo` | Traces HDF5 nettoyées (`2,04 Mo`), alignements (`3,90 Mo`) et manifests CSV (`9,58 Mo`) | **Oui** (`scripts/run_pipeline.py`) | **Attention** : `cleaned_hdf5/` (`2,04 Mo`) est léger et utile pour lire rapidement la référence HDF5 dans la démo 5 min (sinon re-calculée à la volée depuis `data/air_raw/`). Recommandation : garder ces `16,85 Mo` ou régénérer au besoin. | **Proposé (optionnel : recommandation = garder ces `16,85 Mo`, ne supprimer que `cache/` + `optical_flow_112/`)** |
| `data/air_sample/` | `132,32 Mo` | Copie partielle de quelques clips AIR utilisée pour les premiers tests d'intégration | **Oui** (sous-ensemble de `data/air_raw/`) | Aucun (`tests/test_air_real_loader.py` crée ses propres fichiers temporaires) | **Supprimer (proposé)** |
| `data/processed_air_sample/` | `57,76 Mo` | Cache prétraité de `data/air_sample/` | **Oui** | Aucun | **Supprimer (proposé)** |
| `data/processed/` | `41,76 Mo` | Cache prétraité des données factices `dummy_raw` | **Oui** (`run_pipeline.py --config configs/default_dummy.yaml`) | Aucun (`pytest` génère un `tmp_path` dédié) | **Supprimer (proposé)** |
| `data/dummy_raw/` | `3,62 Mo` | Données synthétiques factices initiales | **Oui** (`dummy_generator.py`) | Aucun (`pytest` génère dans `tmp_path`) | **Supprimer (proposé)** |
| Aperçus de 10 s (`data/demo/`) | `0,00 Mo` | *(Déjà remplacés sur place lors de l'export complet 60 s et 155 s ; aucun aperçu 10 s résiduel)* | — | Rien à supprimer (`data/demo/` est gardé comme secours) | **Rien à faire** |
| Caches de pose | `0,00 Mo` | *(Aucun dossier de cache de pose sur disque)* | — | — | **Rien à faire** |

### 3B. Poids tiers hors chemin par défaut (`358,33 Mo` au total — tous re-téléchargeables via `configs/third_party_manifest.json`)

> **Impact sur `pytest`** : `test_third_party_manifest_weights_sha256_match` vérifie tous les poids présents (`>= 3`, soit les 3 poids du chemin par défaut) et `test_air400_deepphys_adapter.py::test_adapter_pretrained_checkpoint_loads_and_runs` est déjà marqué `@pytest.mark.skipif` si `DeepPhys_Deep_Body_best.pth` ou `yolov8m.pt` est absent. Aucun test ne casse si ces poids sont supprimés.

| Chemin | Taille | Rôle | Régénérable (manifeste URL + SHA-256) | Décision proposée |
|---|---:|---|---|---|
| `third_party/weights/hrnet_fidip.pth` | `243,53 Mo` | Variante lourde HRNet-W48 FiDIP (non utilisée par défaut ; défaut = `mobile_fidip.pth`) | **Oui** (`register_third_party.py`) | **Supprimer (proposé)** |
| `third_party/air-400/roi_detectors/yolov8m.pt` | `49,72 Mo` | Détecteur corps Ultralytics (**AGPL-3.0**, jamais chargé dans le chemin par défaut) | **Oui** (`register_third_party.py`) | **Supprimer (proposé)** |
| `third_party/weights/hrnet.pth` | `37,32 Mo` | HRNet adulte 300-W (utilisé uniquement pour la comparaison Étape 2) | **Oui** (`register_third_party.py`) | **Supprimer (proposé)** |
| `third_party/air-400/checkpoints/DeepPhys_Deep_Body_best.pth` | `15,64 Mo` | Checkpoint DeepPhys AIR-400 (désactivé, non évalué indépendamment) | **Oui** (`register_third_party.py`) | **Supprimer (proposé)** |
| `third_party/air-400/roi_detectors/yolov8n-face.pt` | `6,09 Mo` | Détecteur visage origine/licence non clarifiée (jamais chargé par défaut) | **Oui** (`register_third_party.py`) | **Supprimer (proposé)** |
| `third_party/weights/yolo11n-pose.pt` | `5,97 Mo` | YOLO11n-Pose COCO (**AGPL-3.0**, comparaison Étape 1 uniquement) | **Oui** (`register_third_party.py`) | **Supprimer (proposé)** |
| `third_party/Infant-Posture-Estimation/ckpts/3D_pose_based_model/kpts_ckpt.pth` | `0,06 Mo` | Checkpoint posture 3D (hors périmètre v1) | **Oui** (`register_third_party.py`) | **Supprimer (proposé)** |

---

## 4. Supprimé immédiatement (pré-autorisé en Phase 0)

| Chemin | Taille | Rôle | Statut |
|---|---:|---|---|
| `.pytest_cache/` (`1` dossier) | `7,0 Ko` | Cache d'exécution pytest | **Supprimé** |
| `**/__pycache__/` (`17` dossiers dans `src/`, `scripts/`, `tests/`, `third_party/`) | `1 094,0 Ko` | Bytecode Python compilé | **Supprimé** |
| `*.tmp` / dossiers temporaires | `0,0 Ko` | Aucun fichier trouvé | **Rien à supprimer** |

**Total supprimé immédiatement** : `18` dossiers, **`1,075 Mo`**.

---

## 5. Récapitulatif des gains proposés (en attente de ton accord ⛔)

| Lot proposé | Action | Espace libéré |
|---|---|---:|
| **Lot A** — Code `MobileNetV3-Small + GRU`, scripts remplacés, runs `dummy`/`sample` (§2) | Archiver dans `archive/` | `0 Mo` (rangement propre) |
| **Lot B1** — Gros caches `data/processed_air/cache/` + `optical_flow_112/` (§3A) | Supprimer | **`8 579,28 Mo`** (`~8,38 Go`) |
| **Lot B2** — Anciens dossiers `air_sample/`, `processed_air_sample/`, `processed/`, `dummy_raw/` (§3A) | Supprimer | **`235,46 Mo`** |
| **Lot B3** — Reste léger de `data/processed_air/` (`cleaned_hdf5/`, `aligned/`, CSVs) (§3A) | *Optionnel (recommandé : garder)* | `16,85 Mo` |
| **Lot C** — `7` poids tiers hors chemin par défaut (§3B) | Supprimer (re-téléchargeables via manifeste) | **`358,33 Mo`** |
| **Total si A + B1 + B2 + C validés** | Archiver A + Supprimer B1, B2, C | **`9 173,07 Mo`** (`~8,96 Go`) |
