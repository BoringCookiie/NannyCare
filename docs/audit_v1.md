# Audit de vérification v1 (avant Étape 5) — Lecture et re-exécution uniquement

> **Date de l'audit** : 2026-12-04  
> **Portée** : vérification en lecture seule et re-exécution reproductible de l'état actuel du projet NANNYCARE v1 (posture, visage, fréquence respiratoire, interface commune, rapports, traçabilité, confidentialité).  
> **Aucune modification** n'a été apportée aux poids, seuils, configurations, code source ou rapports existants durant cet audit.

---

## Synthèse rapide des statuts

| Section | VÉRIFIÉ | ÉCART | NON VÉRIFIABLE |
|---|---:|---:|---:|
| **A. Reproductibilité des chiffres** | 2 | 2 | 1 |
| **B. Traçabilité composants tiers** | 4 | 2 | 0 |
| **C. Pôle posture** | 3 | 3 | 1 |
| **D. Pôle visage** | 4 | 1 | 0 |
| **E. Pôle respiration** | 1 | 4 | 0 |
| **F. Cohérence entre rapports** | 1 | 3 | 0 |
| **G. Confidentialité et local** | 2 | 1 | 1 |

---

## A. Reproductibilité des chiffres rapportés

| Point vérifié | Statut | Preuve / Détail |
|---|---|---|
| **A1. Sources JSON / scripts des tableaux de `evaluation_report.md` et `etat_v1.md`** | **ÉCART** | Les tableaux **respiration** existants sont tous traçables : Section 1 → `artifacts_air/metrics/day1_optical_flow_logo.json` (`scripts/run_resp_rate_day1.py`) ; Section 2 → `logo_baseline_metrics.json`, `diagnostic_consolidated_374.json`, `v1_validity_checks.json`, `evaluation_metrics.json` ; Sections 5–6 → `spectral_v2_nested_logo_30s.json` + `grp_s013_jun_errors_gt10_{raw,smooth3,smooth5}.csv` (`scripts/run_resp_rate_spectral_v2.py`) ; Section 7 → `spectral_v3_band_subharm_logo_30s.json` (`scripts/run_resp_rate_band_subharm.py`). **ÉCART 1** : `evaluation_report.md` et `etat_v1.md` **ne contiennent encore aucun tableau Posture ni Visage** (ils n'existent que dans `artifacts_air/metrics/step1_posture_syrip_val100.json` et `step2_face_infanface_test200.json`, car l'Étape 5 n'a pas encore tourné). **ÉCART 2 / NON VÉRIFIABLE** : Section 3 de `evaluation_report.md` et ligne 10 de `etat_v1.md` rapportent des tailles/latences d'exports `mobilenet_v3_gru` (`ONNX 4,81 Mo`, `TorchScript 5,23 Mo`, `INT8 4,13 Mo`) dont les fichiers ont été supprimés lors du nettoyage (`artifacts_air/exported/` supprimé) : ces chiffres ne sont plus re-mesurables sans ré-export. |
| **A2. Re-exécution déterministe sur sous-ensemble ~10 %** | **VÉRIFIÉ** | Re-exécution indépendante en lecture seule (0 modification) : (1) **Posture (`SyRIP validate100`, 10/100 images, pas 10, `mobile_fidip` flip=True + `kpts_ckpt`)** : 2 passages consécutifs strictement identiques (`deterministic_exact_match = True`), accuracy sous-échantillon `0,80` (vs `0,86` sur 100 images) ; (2) **Visage (`InfAnFace Test`, 20/200 images, pas 10, `hrnet-r90jt.pth`)** : écart maximal entre 2 passages = **`0,000000 %`**, NME moyenne sous-échantillon `5,785 %` (vs `5,360 %` sur 200 images) ; (3) **Respiration (`old_band_no_fallback`, `GRP_AIR125_S02` 105 fen. + `GRP_AIR125_S05` 133 fen. = 238/2 568 fenêtres ≈ 9,3 %)** : `GRP_AIR125_S02` MAE recalculée `2,525213` vs rapportée `2,525213` (**écart = `0,0`**), Pearson `0,372028` vs `0,372028` (**écart = `0,0`**) ; `GRP_AIR125_S05` MAE `0,631842` vs `0,631842` (**écart = `0,0`**), Pearson `0,927312` vs `0,927312` (**écart = `0,0`**). |
| **A3. Sortie réelle de `pytest` et couverture des tests** | **ÉCART** | `python -m pytest -v` exécuté le 2026-12-04 : **`52 passed in 47.38s`** (copiée verbatim ci-dessous). **ÉCART 1** : `docs/etat_v1.md` (lignes 26–56) affiche une ancienne sortie périmée (`54 passed, 2 warnings in 31.58s`) mentionnant `tests/test_contract_and_model.py` (supprimé et remplacé par `tests/test_contract.py`). **ÉCART 2 (couverture)** : parmi les 52 tests actuels, **aucun** ne couvre `posture_fidip.py`, `face_infanface.py`, `respiration_v1.py`, `pipeline_v1.py` ni la vérification SHA-256 ; `test_air400_deepphys_adapter.py::test_adapter_pretrained_checkpoint_loads_and_runs` ne vérifie que le chargement des poids et la finitude de la sortie sur du bruit synthétique, **pas la qualité prédictive**. |

### Sortie réelle verbatim de `python -m pytest -v` (2026-12-04)

```text
============================= test session starts =============================
platform win32 -- Python 3.11.9, pytest-9.1.1, pluggy-1.6.0
rootdir: C:\Users\aicha\Documents\01_Studies\projects\nannycare
configfile: pyproject.toml
testpaths: tests
plugins: anyio-4.12.1, Faker-40.12.0
collected 52 items

tests\test_air400_deepphys_adapter.py ...                                [  5%]
tests\test_air_real_loader.py ......                                     [ 17%]
tests\test_alignment.py ...........                                      [ 38%]
tests\test_contract.py ...                                               [ 44%]
tests\test_masks.py .......                                              [ 57%]
tests\test_pipeline_e2e.py ...                                           [ 63%]
tests\test_protocol_and_baseline.py ...                                  [ 69%]
tests\test_spectral_flow.py ....                                         [ 76%]
tests\test_splits.py .......                                             [ 90%]
tests\test_windowing.py .....                                            [100%]

============================= 52 passed in 47.38s =============================
```

*(Note : un traceback `Windows fatal exception: access violation` dans `pyarrow/__init__.py` apparaît sur stderr lors de l'import de `pandas`, sans faire échouer aucun test — code de sortie `0`.)*

---

## B. Traçabilité des composants tiers

| Point vérifié | Statut | Preuve / Détail |
|---|---|---|
| **B1. SHA-256 et tailles recalculés aujourd'hui vs manifeste** | **VÉRIFIÉ** | `10 / 10` fichiers de `configs/third_party_manifest.json` ont un SHA-256 et une taille en octets **strictement identiques** lors du recalcul du 2026-12-04 (voir tableau ci-dessous). |
| **B2. Exactitude des URLs et dates dans `third_party_manifest.json`** | **ÉCART** | **ÉCART 1 (URL InfAnFace)** : `configs/third_party_manifest.json` ligne 169 indique `https://coe.northeastern.edu/Research/AClab/InfAnFace.zip` (qui retourne HTTP 404) ; l'URL officielle réelle utilisée au téléchargement est `https://coe.northeastern.edu/Research/AClab/InfAnFace/InfAnFace.zip`. **ÉCART 2 (dates)** : `scripts/register_third_party.py` a écrasé `date_utc` des 4 poids Google Drive avec l'horodatage de la relance `--no-download` (`2026-12-03T23:16:05+00:00`) au lieu de leur date de téléchargement réelle (`2026-12-03T23:01:43+00:00`). |
| **B3. Licences code et poids (citation directe des fichiers LICENSE)** | **ÉCART** | Certains dépôts n'ont aucun fichier LICENSE → **licence non clarifiée** pour le code et/ou les poids (voir citations exactes ci-dessous). |
| **B4. Origine `hrnet-r90jt.pth` (auteurs InfAnFace vs communautaire MMInfant Hugging Face)** | **VÉRIFIÉ** | Comparaison cryptographique directe via l'API Hugging Face (`https://huggingface.co/api/models/ShaneXan/MMInfant-HRNet-R90JT/tree/main`) : notre fichier local issu du Drive officiel des auteurs (`39 131 264` octets, SHA-256 `d35fd8d6f9129524d08c5f5e9cb72efff7845d3004bd6553061a53a9fb4f498f`) est **différent** du fichier communautaire `ShaneXan/MMInfant-HRNet-R90JT/hrnet-r90jt.pth` (`39 387 431` octets, SHA-256 LFS `69caf92728d961b319159cc04ea44497b66718ad7cf99c8224b3e3c7b8a1a8e5`). |
| **B5. Absence de chargement de `yolov8m.pt` et `yolov8n-face.pt` dans le chemin par défaut** | **VÉRIFIÉ** | Dans le chemin par défaut (`scripts/run_v1_pipeline.py` → `src/nannycare/pipeline_v1.py` avec `pose_variant="mobile"`, `resp_backend="spectral_old_band"`), aucune classe `YOLO` ni module `ultralytics` n'est importé ni appelé. Les seules occurrences dans le chemin par défaut sont des commentaires/docstrings (`pipeline_v1.py:11,131,183` ; `respiration_v1.py:10,45`). `air400_deepphys.py:30-31` définit les constantes de chemin `DEFAULT_BODY_DETECTOR` / `DEFAULT_FACE_DETECTOR`, mais `Air400DeepPhysAdapter` n'est instancié que si `--resp-backend deepphys` (et même dans ce cas `pipeline_v1.py:131` passe `load_detectors=False`). |
| **B6. Signalement du brevet US 2024/0193809** | **VÉRIFIÉ** | Demande de brevet **US 2024/0193809 A1** (« Infant 2D pose estimation and posture detection system », Northeastern University, inventeurs S. Ostadabbas, X. Huang, N. Fu, S. Liu) portant sur le système FiDIP de pose et de posture du bébé : **à porter à la connaissance de l'encadrant** (aucune conclusion juridique tirée). Déjà signalé dans `evaluation_report.md:284` et `etat_v1.md:98`. |

### Tableau des composants tiers du pipeline par défaut (SHA-256 recalculé le 2026-12-04)

| Composant (pipeline par défaut) | URL source exacte | Date manifeste (UTC) | Taille (octets) | SHA-256 recalculé le 2026-12-04 | Licence code (citation fichier) | Licence poids |
|---|---|---|---:|---|---|---|
| `mobile_fidip.pth` | `https://drive.google.com/uc?id=1aHaBwO3XBYtFXI7cDMRIzMWRffIJzrQU` | `2026-12-03T23:16:05+00:00` *(voir ÉCART B2)* | `16 671 259` | `bd0b7548b1f1158f0a8a97d022305547343c835e7d4027727a978d2d7a4cbca1` | **Licence non clarifiée** — aucun fichier `LICENSE` ; `README.md:179` : `"This code is for non-commertial purpose only."` | **Licence non clarifiée** |
| `kpts_ckpt.pth` *(2D, 4 classes)* | `https://github.com/ostadabbas/Infant-Posture-Estimation/blob/1bd704333a4a0b2f10dd1eec10658a69778d7d8e/ckpts/2D_pose_based_model/kpts_ckpt.pth` | `2026-12-03T22:58:47+00:00` | `61 758` | `91420b810b9e40ab4bcb596e0fc1ab8f0e23dfc7c39880823a62c4fead19a048` | **Licence non clarifiée** — aucun fichier `LICENSE` ; `README.md:93` : `"This code is for non-commercial purpose only."` | **Licence non clarifiée** |
| `hrnet-r90jt.pth` *(InfAnFace)* | `https://drive.google.com/uc?id=1hWW6rd5wmUAhXekmDh9ds0p8tvh-rPsv` | `2026-12-03T23:16:05+00:00` *(voir ÉCART B2)* | `39 131 264` | `d35fd8d6f9129524d08c5f5e9cb72efff7845d3004bd6553061a53a9fb4f498f` | **MIT** — `third_party/Infant-Facial-Landmark/license:1-5` : `"MIT License / Copyright (c) 2022 Sarah Ostadabbas / Permission is hereby granted, free of charge..."` | **Licence non clarifiée** *(README:28 porte sur les datasets : `"Non-commercial Purposes"`)* |

*(Composants optionnels / comparaison hors chemin par défaut — tous vérifiés `sha_match=True` le 2026-12-04 : `hrnet_fidip.pth` `bfbf9df2...`, `hrnet.pth` `4f5621f8...`, `DeepPhys_Deep_Body_best.pth` `66e21247...` [code `third_party/air-400/LICENSE:1-5` : `"MIT License / Copyright (c) 2025 snowclipsed"` ; poids : **licence non clarifiée**], `yolov8m.pt` `5d4a90cd...` [AGPL-3.0], `yolov8n-face.pt` `d545bf1a...` [**licence non clarifiée**], `yolo11n-pose.pt` `869e83fc...` [AGPL-3.0].)*

---

## C. Pôle posture

| Point vérifié | Statut | Preuve / Détail |
|---|---|---|
| **C1. Poids utilisés par défaut vs évalués** | **ÉCART** | Défaut pipeline (`scripts/run_v1_pipeline.py:21-22`, `src/nannycare/pipeline_v1.py:106-119`) : `mobile_fidip.pth` + `kpts_ckpt.pth` (`2D_pose_based_model`), avec **`pose_flip_test=False` et `bbox_xywh=None` (`full_frame`)**. **ÉCART** : les scores de l'Étape 1 (`AP = 80,19 %`, `acc = 86,0 %`, `Prone recall = 90,2 %`) ont été mesurés dans `scripts/eval_step1_posture.py:348,354` avec **`flip_test=True` ET `bbox_xywh = clean_bbox` (GT)** — la configuration exacte par défaut (`flip_test=False` + `full_frame`) n'a pas été évaluée sur `SyRIP validate100`. |
| **C2. Jeux d'entraînement vs évaluation + intersection vide** | **VÉRIFIÉ** *(avec réserve `NON VÉRIFIABLE` sur sélection d'epoch de `kpts_ckpt.pth`)* | Selon `third_party/Infant-Pose-Estimation/README.md` et `third_party/Infant-Posture-Estimation/README.md` : FiDIP entraîné sur `SyRIP train` (`200R_1000S` = 1 200 images) ; posture 2D entraînée sur `SyRIP_Posture/train600` (600 images) ; évaluation effectuée **uniquement sur `SyRIP_Posture/validate100` (100 images)**. Intersections vérifiées par script (`file_name` ET `original_file_name`) : `validate100 ∩ train600 = ∅` (`0/600`), `validate100 ∩ 200R = ∅` (`0/200`), `validate100 ∩ 1000S = ∅` (`0/1000`), `validate100 ∩ 200R_1000S = ∅` (`0/1200`). **Réserve `NON VÉRIFIABLE`** : `kpts_ckpt.pth` contient `{'acc': 87.0, 'epoch': 399}` dans son dictionnaire, soit exactement l'accuracy sur `validate100` en keypoints GT (`87,0 %`) — impossible de prouver que les auteurs n'ont pas sélectionné l'epoch 399 sur `validate100`. |
| **C3. Classes réelles du checkpoint, tableau de correspondance et comportement pour « côté »** | **ÉCART** | Classes réelles de `kpts_ckpt.pth` (`val_kpts_syrip_4class.py:200`) : `0: Supine` → `dos`, `1: Prone` → `ventre`, `2: Sitting` → `autre_assis`, `3: Standing` → `autre_debout`. **ÉCART structurel** : **la classe « côté » n'existe pas dans `kpts_ckpt.pth`** (`MISSING_TARGET_POSTURE_CLASSES = ("cote",)` dans `posture_fidip.py:42`). Pour un nourrisson couché sur le côté, le pipeline **ne peut jamais renvoyer `"cote"`** : `Classifier_kpts` applique un `Softmax` sur les 4 classes existantes et force la prédiction dans l'une des 4 classes (`dos`, `ventre`, `autre_assis` ou `autre_debout`). |
| **C4. Matrice de confusion complète, rappel « ventre » et effectifs** | **VÉRIFIÉ** | Sur `SyRIP validate100` (`n = 100` : `Supine=43`, `Prone=41`, `Sitting=11`, `Standing=5` — noter les très faibles effectifs de `Sitting=11` et `Standing=5`, non fiables statistiquement) : **`mobile_fidip` (`flip=True`, GT bbox) → `kpts_ckpt`** : `accuracy = 86,0 %`, **rappel `Prone` (`ventre`) = `90,2 %` (`37/41`)**, matrice `[[35, 3, 5, 0], [2, 37, 0, 2], [0, 1, 10, 0], [0, 0, 1, 4]]` (`artifacts_air/metrics/step1_posture_syrip_val100.json:358-421`). **`hrnet_fidip` → `kpts_ckpt`** : `accuracy = 90,0 %`, **rappel `Prone` = `92,7 %` (`38/41`)**, matrice `[[38, 1, 4, 0], [1, 38, 1, 1], [1, 0, 10, 0], [0, 0, 1, 4]]`. |
| **C5. Comportement sur image vide, floue et SANS bébé (`valid` doit être `False`)** | **ÉCART** | Test réel sur `NannycareV1Pipeline.process_frame_and_buffer` (défaut `mobile_fidip`) : `None` → `valid=False` ; `empty_0x0` → `valid=False` ; `black_frame` → `valid=False` ; `blur_strong (k51, σ20, lap=1,49)` → `valid=False` ; `blur_medium (k21, σ5, lap=1,92)` → `valid=False`. **ÉCART CRITIQUE (sans bébé)** : sur un **berceau vide à barreaux (`no_baby_crib_bars`, `lap=1205,0`)**, le pipeline renvoie **`posture.valid = True` (`classe = "autre_assis"`, `confiance = 0,8895`)** ; sur du **bruit aléatoire pur (`no_baby_random_noise`, `lap=48587,1`)**, il renvoie **`posture.valid = True` (`classe = "autre_assis"`, `confiance = 0,9752`)** ! Cause : `mobile_fidip` (`flat_softmax`, `min_conf=0,005`) n'a pas de détecteur de présence humaine et dépasse `0,005` même sur du bruit pur. *(Visage et respiration renvoient bien `valid=False` sur ces deux cas.)* |

---

## D. Pôle visage

| Point vérifié | Statut | Preuve / Détail |
|---|---|---|
| **D1. Poids utilisés et indépendance `InfAnFace Test` (200) vs `Train` (210)** | **VÉRIFIÉ** | Poids : `hrnet-r90jt.pth` (infantile, entraîné sur `300-W + InfAnFace Train 210` selon `experiments/300w/hrnet-r90jt.yaml:8`) et `hrnet.pth` (référence adulte `300-W`). Évaluation strictement sur `InfAnFace Test` (`200` images : `google` + `youtube`). Intersection vérifiée par script : `infanface_test.csv (200) ∩ infanface_train.csv (210) = ∅` (`0` image commune). |
| **D2. NME par sous-ensemble (`Common` / `Challenging`), infantile vs adulte** | **VÉRIFIÉ** | Source : `artifacts_air/metrics/step2_face_infanface_test200.json` (`scripts/eval_step2_face.py`). **`hrnet-r90jt.pth` (infantile)** : Full (`n=200`) `5,36 %` (méd. `4,78 %`, `FR@10% = 2,5 %`) ; **`Common` (`n=80`) `4,56 %`** (`FR@10% = 0,0 %`) ; **`Challenging` (`n=120`) `5,90 %`** (`FR@10% = 4,2 %`). **`hrnet.pth` (adulte 300-W)** : Full (`n=200`) `13,64 %` (méd. `5,93 %`, `FR@10% = 24,0 %`) ; **`Common` (`n=80`) `5,16 %`** ; **`Challenging` (`n=120`) `19,30 %`** (`FR@10% = 40,0 %`). |
| **D3. Règle « visage couvert » : calibration sans fuite, faux positifs, mention non validé réel** | **VÉRIFIÉ** | Règle exacte (`face_infanface.py:303-312`) : moyenne des pics de heatmap `hrnet-r90jt.pth` sur les 29 repères nez (`27..35`) + bouche (`48..67`) `< 0,170`. Seuil calibré **uniquement sur `InfAnFace Train` (`210` images)** (`eval_step2_face.py:242-261`, `bal_acc Train = 0,997`), gelé avant test. Résultats sur `InfAnFace Test` (`200` images) : occlusion synthétique opaque complète nez+bouche (`3` styles) → **`recall = 100,0 %` (`200/200`)**, **taux de fausses détections (FP) sur visages non occlus = `0,0 %` (`0/200` tous, `0/172` non occlus naturels)**, `AUC = 1,000`. Stress tests honnêtes : occlusion partielle synthétique bouche seule → `8/200` (`4,0 %`) détectées ; `28` occlusions naturelles partielles d'InfAnFace Test → `0/28` détectées. **Statut : non validé sur données réelles** (`step2_face_infanface_test200.json:92`). |
| **D4. Taux d'échec / hors-visage de la ROI visage dérivée de la pose (`estimate_face_box_from_pose`)** | **ÉCART** | Mesuré aujourd'hui sur les `100` images de `SyRIP validate100` (toutes ont des keypoints tête GT `0..4`, `bbox_head` étant vide `[]` dans le JSON) : en mode **pipeline par défaut (`mobile_fidip`, `flip=False`, `full_frame`)** → `face_box is None` = `0/100` (`0 %`), nez GT hors `face_box` = **`5/100` (`5,0 %`)**, `< 50 %` des points tête GT dans `face_box` = **`3/100` (`3,0 %`)**, **`IoU < 0,10` vs boîte tête GT = `12/100` (`12,0 %`)** (IoU moyen `0,653`, médian `0,748`), et `InfAnFace` renvoie `visage.valid = False` sur **`41/100` (`41,0 %`)** images (incluant postures ventre/dos tournés). Comparaison avec bbox corps GT : `IoU < 0,10` tombe à **`1/100` (`1,0 %`)** (IoU moyen `0,820`, médian `0,855`). Ce taux d'échec de `12 %` (`IoU < 0,10`) en mode `full_frame` n'était ni mesuré ni documenté auparavant. |
| **D5. Aucun modèle d'expressions faciales utilisé ni revendiqué** | **VÉRIFIÉ** | Aucun code ni modèle d'expressions faciales n'existe dans `src/nannycare/`. Mentionné explicitement dans `face_infanface.py:13`, `docs/interfaces_v1.md:57` et `step2_face_infanface_test200.json:239`. *(À recopier aussi dans `evaluation_report.md` et `etat_v1.md` lors de l'Étape 5.)* |

---

## E. Pôle respiration

| Point vérifié | Statut | Preuve / Détail |
|---|---|---|
| **E1. ROI évaluée (zone centrale 50 %) vs ROI par défaut du pipeline v1** | **ÉCART** | **ÉCART MAJEUR** : l'évaluation LOGO imbriquée (`ΔMAE = −0,445` sur 6 folds / `−0,935` sur 5 folds, `spectral_v3_band_subharm_logo_30s.json`) utilisait la **zone centrale 50 % (`roi_frac = 0.5`)** de l'image complète. Or le pipeline v1 par défaut (`src/nannycare/pipeline_v1.py:207-214`) calcule `body_box = derive_body_bbox_from_pose(...)` et le passe en `roi_box_xywh=body_box` à `SpectralRespirationEstimator.estimate_window`, qui recadre l'image sur `body_box` et met `roi_frac = 1.0` (`respiration_v1.py:150`). Les deux configurations sont donc **différentes**. |
| **E2. Variante ROI issue de la pose marquée « non validée » dans les rapports** | **ÉCART** | Confirmé qu'elle n'a **jamais** été évaluée en LOGO imbriqué ; **ÉCART** : elle n'est pas encore mentionnée ni marquée « non validée » dans `reports_air/evaluation_report.md` ni `docs/etat_v1.md` (ni dans `docs/interfaces_v1.md`). |
| **E3. Seuils de confiance et mouvement inchangés depuis l'évaluation + hashes configs** | **ÉCART** | **ÉCART MAJEUR sur le seuil de mouvement hors bande (`oob_energy_max`)** : dans l'évaluation LOGO imbriquée (`artifacts_air/metrics/spectral_v2_nested_logo_30s.json`), les seuils réels calibrés sur train étaient `selected_conf_thr = 0,60` (tous les 6 folds) et **`selected_motion_thr` compris entre `0,0101` et `0,0467`** (quantiles `0,90`–`0,95`, et `None` sur fold 5 à `q=1,00`). Or `src/nannycare/models/respiration_v1.py:74` code en dur **`oob_energy_max = 2.0`** (soit **40× à 200× trop haut**, rendant le garde-fou mouvement quasi inactif !), et `fallback_median_bpm = 22.5` (fixe vs médianes train `22,17–24,06` par fold). Hashes SHA-256 actuels : `configs/air400_real.yaml` = `86fbd55fe02d8a9899a6b252c82e3999505ec5c60404dcb41eda3743e94ba8ab` ; `configs/interface_contract_v0.yaml` = `3c780b6e62d1052ff2ce13cdd4e7b30462430cfcfea4883153d233cb977d944a` ; `src/nannycare/models/respiration_v1.py` = `fc511f33da181960686ae91f97b859f38585f3d4f8674ef0910b6d3d6f0a5266` ; `scripts/run_resp_rate_spectral_v2.py` = `ab01e7e359fc4715b1f16a2ba3d6704936bbbaf1125292755396c4df819282f3` ; `scripts/run_resp_rate_band_subharm.py` = `7eabad3ce1f7447c4703f12ebec61851102fcbf605ef516c907bcfaffea8c97f`. *(Aucun hash de config n'était stocké dans les JSON de la dernière évaluation → comparaison historique des hashes de config `NON VÉRIFIABLE`.)* |
| **E4. `DeepPhys_Deep_Body_best.pth` : aucun score indépendant + libellé exact** | **VÉRIFIÉ** *(partiel : à reporter dans les rapports MD)* | Dans `artifacts_air/metrics/step3_respiration_audit_and_latency.json` (`checkpoint_provenance_audit`) et `evaluation_report.md:254` / `etat_v1.md:68`, aucun score indépendant n'est rapporté et le pli est marqué non documenté. Toutefois, la formulation exacte « poids des auteurs, non évalué de façon indépendante » reste à inscrire dans le tableau récapitulatif de `evaluation_report.md` et `etat_v1.md` (Étape 5). |
| **E5. Mention « signal secondaire, 30 s d'historique requis, ne déclenche pas d'alerte seul »** | **ÉCART** | « ne déclenche pas d'alerte seul » figure dans `evaluation_report.md:3`, `etat_v1.md:3`, `docs/interfaces_v1.md:9,68` ; la fenêtre de `30 s` est mentionnée, mais la formulation explicite **« signal secondaire, 30 s d'historique requis, ne déclenche pas d'alerte seul »** n'apparaît pas encore telle quelle dans `evaluation_report.md`, `etat_v1.md` et `docs/interfaces_v1.md`. |

---

## F. Cohérence entre rapports (`reports_air/evaluation_report.md` et `docs/etat_v1.md`)

| Point vérifié | Statut | Preuve / Détail |
|---|---|---|
| **F1. Contradictions, en-têtes périmés, écarts numériques entre `evaluation_report.md` et `etat_v1.md`** | **ÉCART** | **0 section dupliquée**, mais **6 incohérences / éléments périmés** identifiés :<br>1. **En-têtes et périmètre périmés** : `evaluation_report.md:1-3` et `etat_v1.md:1-3` indiquent encore `(Fréquence respiratoire uniquement)` alors que la v1 couvre désormais 3 pôles (posture, visage, respiration) et que leur section `Composants tiers` en bas liste déjà FiDIP, Posture et InfAnFace.<br>2. **Sortie `pytest` périmée dans `etat_v1.md:24-56`** : affiche `54 passed, 2 warnings` avec `test_contract_and_model.py` (supprimé) au lieu de `52 passed` (`test_contract.py`).<br>3. **Exports `mobilenet_v3_gru` supprimés toujours présentés comme actifs** : `etat_v1.md:10` (dans `## 1. Ce qui fonctionne`) et `evaluation_report.md:70-83` (Section 3) listent des fichiers `.onnx` / `.pt` supprimés du disque.<br>4. **Contradiction sur la nulle Pearson dans `evaluation_report.md`** : lignes `6`, `23` et `52` comparent encore la moyenne des 6 folds (`+0,405`) à `p95 = 0,136` (nulle single-fold), alors que Section 7.4 (`lignes 232-238`) et `etat_v1.md:8` corrigent à `p95 = 0,092`.<br>5. **Écart d'arrondi sur le taux de repli** : `evaluation_report.md:109` indique `Taux retenu 38,8 %` et ligne `125` indique `61,2 %` de repli, tandis que `evaluation_report.md:203` et `etat_v1.md:16` indiquent `61,3 %` (`100 - 38,75 = 61,25 %`).<br>6. **Identité des sujets AIR-125/400** : `evaluation_report.md:4` et `etat_v1.md:3,20` disent toujours `groupes de session (AMBIGU), non des nourrissons identifiés` alors que le dépôt officiel cloné `third_party/air-400/README.md:140-142` documente 18 sujets indépendants (15 locaux). *(À noter sans effacer l'historique des 6 groupes LOGO.)* |
| **F2. Présentation « notre modèle » ou sur-interprétation de résultats** | **VÉRIFIÉ** *(avec 1 réserve mineure)* | **Aucune phrase** dans `evaluation_report.md` ni `etat_v1.md` ne présente un modèle tiers comme « notre modèle » (`0` occurrence). Réserve : `evaluation_report.md:52` affirme que `+0,405` est « très au-dessus de la nulle (`p95 = 0,136`) » en citant la mauvaise nulle (corrigé en 7.4 : la vraie nulle 6-folds est `0,092`, donc la conclusion reste vraie mais le chiffre cité ligne 52 est impropre). |
| **F3. Affirmations sans chiffre ni source** | **ÉCART** | Aucun « excellent » ni « résolu », mais 3 formulations qualitatives à durcir :<br>- `evaluation_report.md:52` : « *l'estimateur spectral est nettement meilleur que la constante* » (chiffré juste avant pour 2 groupes, mais formulation subjective).<br>- `evaluation_report.md:125` : « *Progrès réel mais réserves majeures* » (subjectif).<br>- `etat_v1.md:5,10` : le titre `## 1. Ce qui fonctionne` contient les exports `mobilenet_v3_gru` (supprimés) et l'estimateur `old_band_fb_smooth3` qui a `61,3 %` de repli et ne bat la constante que sur `3/6` folds (ce qui est expliqué en section 2 mais rend le titre de section 1 trop optimiste). |

---

## G. Confidentialité et exécution locale

| Point vérifié | Statut | Preuve / Détail |
|---|---|---|
| **G1. Aucun appel réseau à l'inférence (séparation téléchargement / inférence)** | **VÉRIFIÉ** *(avec réserve sur code tiers optionnel)* | Recherche exhaustive de `requests`, `urllib`, `http.client`, `huggingface_hub`, `torch.hub`, `gdown`, `wget`, `curl`, `socket` dans tous les fichiers `src/nannycare/**/*.py` et `scripts/run_v1_pipeline.py` : **`0` occurrence**. Les téléchargements sont isolés dans `scripts/register_third_party.py`. *Réserve code tiers hors chemin par défaut* : `third_party/air-400/processors/pre_processor.py:1019-1022` appelle `raft_large(weights=Raft_Large_Weights.DEFAULT)` si `of_method="raft"` était demandé (jamais utilisé ici) ; et `ultralytics.YOLO(...)` pourrait télécharger automatiquement si un chemin inexistant était passé (non appelé par défaut). |
| **G2. Exclusions `.gitignore`, état Git, absence de synchro cloud** | **ÉCART / NON VÉRIFIABLE** | **État Git** : dépôt **non initialisé** (`git status` → `fatal: not a git repository`). **Exclusions `.gitignore`** : `data/`, `data/air_raw/`, `artifacts*/`, `reports*/`, `*.mp4`, `*.hdf5`, `*.npy`, `*.pt`, `*.pth`, `third_party/weights/`, `third_party/air-400/checkpoints/`, `third_party/air-400/roi_detectors/`, `third_party/air-400/output/` sont exclus. **ÉCART** : **`third_party/` entier n'est PAS exclu dans `.gitignore`** (si Git était initialisé, les dépôts clonés, figures `.png` et `.pptx` de `third_party/` seraient suivis). **Synchro cloud** : le chemin `c:\Users\aicha\Documents\01_Studies\projects\nannycare` est en dehors de `ONEDRIVE=C:\Users\aicha\OneDrive`, mais l'absence d'un autre agent de synchronisation Windows sur `Documents\` est **NON VÉRIFIABLE** depuis le sandbox seul. |
| **G3. Aucune image de bébé dans les rapports ou figures versionnés** | **VÉRIFIÉ** *(avec réserve `third_party/`)* | `0` fichier image/vidéo dans `docs/`, `reports/`, `reports_air/`, `reports_air_sample/` et `0` balise `![](...)` dans les Markdown de `docs/` et `reports_air/`. *Réserve* : `third_party/Infant-Facial-Landmark/images/` (exemples publics du README InfAnFace) et `third_party/air-400/results/` contiennent des images issues des dépôts tiers clonés (à exclure en ignorant `third_party/`). |

---

## Liste des écarts classés par gravité

### Gravité 1 — Critique (invalide un chiffre ou un comportement de sécurité)
1. **[E1 + E2] Divergence ROI respiration entre évaluation (`roi_frac=0.5` central) et pipeline v1 (`body_box` issu de la pose, `roi_frac=1.0`)** : les métriques `ΔMAE = −0,445 / −0,935` ne s'appliquent **pas** à la variante ROI-pose exécutée par défaut dans `pipeline_v1.py`, et cette variante n'est pas marquée « non validée » dans les rapports.
2. **[E3] Seuil mouvement hors bande `oob_energy_max = 2.0` codé en dur dans `respiration_v1.py:74`** vs **`0,0101–0,0467`** calibrés dans l'évaluation LOGO (`spectral_v2_nested_logo_30s.json`) : le garde-fou mouvement du pipeline v1 est `40×` à `200×` trop permissif par rapport à l'évaluation.
3. **[C5] Faux positif critique sur image SANS bébé** : `mobile_fidip.pth` + `kpts_ckpt.pth` renvoie **`posture.valid = True` avec confiance `0,89–0,98` (`autre_assis`)** sur un berceau vide texturé ou du bruit aléatoire pur (alors que `valid` doit être `False`).
4. **[C1] Écart de configuration Pose entre évaluation (`flip_test=True`, GT bbox) et pipeline par défaut (`flip_test=False`, `full_frame`)** : les scores `AP = 80,19 %` / `Prone recall = 90,2 %` ne correspondent pas à la configuration par défaut de `pipeline_v1.py`.
5. **[D4] Taux d'échec de la ROI visage dérivée de la pose en mode `full_frame`** : **`12/100` (`12,0 %`)** ont `IoU < 0,10` vs boîte tête GT (vs `1/100` avec bbox corps GT) et `5/100` laissent le nez GT hors boîte ; cet écart n'était pas documenté.

### Gravité 2 — Majeure (validité documentaire / lacune structurelle / tests)
6. **[C3] Absence de classe « côté » dans `kpts_ckpt.pth`** : un bébé sur le côté est forcément forcé dans `dos`, `ventre`, `autre_assis` ou `autre_debout`.
7. **[C2] Sélection probable d'epoch sur `validate100` pour `kpts_ckpt.pth`** (`epoch=399, acc=87.0` dans le checkpoint = exactement `87,0 %` sur `validate100` GT) — indépendance complète `NON VÉRIFIABLE`.
8. **[A1 + F1] Rapports `evaluation_report.md` et `etat_v1.md` non encore mis à jour pour v1 multi-pôles** : en-têtes périmés (« Fréquence respiratoire uniquement »), tableaux Posture/Visage/Latence complète absents, sortie `pytest` périmée (`54 passed` avec fichier supprimé au lieu de `52 passed`), et exports `mobilenet_v3_gru` supprimés toujours listés dans « Ce qui fonctionne ».
9. **[A3] Couverture `pytest` incomplète** : aucun test unitaire pour `posture_fidip.py`, `face_infanface.py`, `respiration_v1.py`, `pipeline_v1.py` ni vérification SHA-256 ; le test DeepPhys ne vérifie pas la qualité.

### Gravité 3 — Modérée (licences / confidentialité / cohérence)
10. **[B3] Licences non clarifiées** : aucun fichier `LICENSE` dans `Infant-Pose-Estimation` et `Infant-Posture-Estimation` (README « non-commercial only »), et licence des poids non explicitée sur les dossiers Drive/Northeastern.
11. **[G2] `third_party/` non exclu dans `.gitignore`** (seuls certains sous-dossiers et `*.pt`/`*.pth` le sont ; des figures tiers pourraient être suivies si Git est initialisé).
12. **[F1] Nulle Pearson `0,136` vs `0,092`** toujours présente dans les lignes 6, 23 et 52 de `evaluation_report.md` (contredite par Section 7.4).
13. **[E5] Mention explicite incomplète** : ajouter textuellement « signal secondaire, 30 s d'historique requis, ne déclenche pas d'alerte seul » dans les rapports et `interfaces_v1.md`.

### Gravité 4 — Mineure (métadonnées / rédaction)
14. **[B2] Erreurs mineures dans `third_party_manifest.json`** : URL `InfAnFace.zip` manquait `/InfAnFace/` (404) ; `date_utc` des 4 poids Drive écrasée par la relance `--no-download`.
15. **[F1 + F3] Arrondi `61,2 %` vs `61,3 %`** et 3 formulations qualitatives (`nettement meilleur`, `progrès réel`, titre `Ce qui fonctionne`) dans `evaluation_report.md` / `etat_v1.md`.

---

## Liste des corrections proposées (NON appliquées dans ce tour)

1. **Pôle respiration (`respiration_v1.py` & `pipeline_v1.py`) — Écarts E1, E2, E3** :
   - Remettre par défaut dans `pipeline_v1.py` la **ROI centrale 50 %** (`roi_box_xywh=None`) pour rester aligné avec la configuration évaluée en LOGO (`ΔMAE = −0,445 / −0,935`), et mettre la ROI issue de la pose en option explicite marquée **« non validée en LOGO »** ;
   - Aligner `oob_energy_max` sur la médiane des seuils calibrés en CV interne (`~0,011` à `0,037`, ou exposer le seuil exact issu du train sans jamais l'inventer à `2.0`).
2. **Pôle posture (`posture_fidip.py` & `eval_step1_posture.py`) — Écarts C1, C5, D4** :
   - Ajouter un garde-fou anti-« image sans bébé » sur `mobile_fidip` (seuil plus strict sur les pics de heatmap `flat_softmax` + cohérence géométrique minimale du squelette, vérifié sur images vides/berceau vide/bruit ET sur `SyRIP validate100` pour mesurer l'impact sur le rappel) ;
   - Évaluer aussi la configuration exacte par défaut (`mobile_fidip`, `flip_test=False`, `full_frame`) sur `SyRIP validate100` (AP, accuracy, rappel `Prone`, taux d'échec ROI visage) afin que les chiffres du rapport correspondent exactement au pipeline livré.
3. **Manifeste tiers & `.gitignore` — Écarts B2, B3, G2** :
   - Corriger l'URL `InfAnFace/InfAnFace.zip` et préserver `iso_mtime(path)` quand `--no-download` est utilisé dans `scripts/register_third_party.py` ;
   - Remplacer « vraisemblablement soumis... » par **« licence non clarifiée »** partout où aucun fichier de licence de poids n'existe ;
   - Ajouter `third_party/` dans `.gitignore`.
4. **Tests unitaires & rapports (Étape 5) — Écarts A1, A3, E4, E5, F1, F3** :
   - Ajouter les tests unitaires Étape 5 (format de sortie de chaque module, `valid=False` sur vide/flou/sans bébé, vérification SHA-256 des poids contre `configs/third_party_manifest.json`) ;
   - Mettre à jour `reports_air/evaluation_report.md` et `docs/etat_v1.md` : tableau récapitulatif des 3 pôles (source, licence, jeu indépendant, métrique principale, latence machine de dev, statut), mention exacte `signal secondaire, 30 s d'historique requis, ne déclenche pas d'alerte seul`, mention `DeepPhys_Deep_Body_best.pth : poids des auteurs, non évalué de façon indépendante`, mention `aucun modèle d'expressions faciales`, suppression des références actives aux exports supprimés `mobilenet_v3_gru`, correction de la nulle `0,136 → 0,092` en tête, harmonisation `61,2 % / 61,3 %`, et copie verbatim de la nouvelle sortie `pytest`.
