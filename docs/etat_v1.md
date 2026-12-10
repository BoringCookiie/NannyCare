# État de la v1 — NANNYCARE (Posture, Visage, Fréquence respiratoire)

> **Périmètre v1 (100 % local, sans cloud, sans fusion ni seuils d'alerte)** : pipeline unifié 3 pôles ([`scripts/run_v1_pipeline.py`](../scripts/run_v1_pipeline.py), contrat [`docs/interfaces_v1.md`](interfaces_v1.md)). Tous les modèles tiers sont présentés comme « poids des auteurs, évalués par nous » (jamais « notre modèle »).
> **Note d'architecture** : **le réseau `MobileNetV3-Small + GRU` a été abandonné** (poids et exports supprimés ; score défavorable `MAE = 5,369` sur `GRP_JAN16` conservé) ; **livrables v1 = estimateur spectral non appris (`old_band_fb_smooth3`) + poids tiers officiels**.
> **Respiration** : **signal secondaire, 30 s d'historique requis, ne déclenche pas d'alerte seul.** `DeepPhys_Deep_Body_best.pth` : **poids des auteurs, non évalué de façon indépendante**.
> **Visage** : **aucun modèle d'expressions faciales**. Règle « visage couvert » : **validation sur occlusions synthétiques, non validé sur données réelles**.
> **Sujets `AIR_125 + AIR_400` (`third_party/air-400/README.md`, lignes 138–142)** :
> > `The [**AIR-400** dataset](https://coe.northeastern.edu/Research/AClab/AIR-400/) ([alternate link](https://drive.google.com/drive/folders/1-bYcnAFy15y_sff9-izpPSGS-cinzEut?usp=share_link)) consists of two parts:`
> > `- **AIR-125** — original dataset (125 videos from 8 subjects, labeled S01 through S08, with S06, S07, and S08 provided as public web links)`
> > `- **AIR-400** — expanded dataset (275 videos from 10 additional subjects from the same study, labeled S01 through S10; these subject IDs are independent from those in AIR-125)`
>
> Les 18 sujets (`15` locaux hors `AIR_125/S06–S08`) étant documentés comme distincts et indépendants entre `AIR-125` et `AIR-400`, nos **6 groupes LOGO** sont des **fusions prudentes de dossiers de sujets** (donc **au moins aussi conservateurs que le leave-one-subject-out**).

---

## 1. Tableau récapitulatif final v1 (configuration exacte du pipeline livré)

> **Latences** : mesurées sur **machine de développement** (`scripts/run_v1_pipeline.py` sur `AIR_125/S05/001.mp4`, `35 s`, RTX 3060 / CPU dev), **NON sur matériel embarqué cible**. Total pas 1 Hz hors respiration : **`199,9 ms` GPU / `245,4 ms` CPU** ; avec fenêtre respiration `30 s` : **`1 481,3 ms` GPU / `1 494,9 ms` CPU**.

### Pôle 1 — Posture

| Composant | Source des poids | Licence | Jeu indépendant | Métrique principale (config livrée) | Latence machine de dev (GPU / CPU) | Statut |
|---|---|---|---|---|---|---|
| **Pose 2D** (`mobile_fidip.pth`, `flip=False`, `full_frame`, garde-fou actif) | Poids des auteurs (`ostadabbas/Infant-Pose-Estimation`), évalué par nous | Code : licence non clarifiée (README : « non-commercial only ») ; Poids : licence non clarifiée | **Oui** (`SyRIP validate100`, `0` chevauchement `train600`/`200R_1000S`) | `AP = 43,77 %`, `AP50 = 76,76 %`, `PCK@0.20 = 84,0 %`, taux valide `97,0 %` (`97/100`), FP négatifs réservés (hors-échantillon) `4,3 %` (`4/93`) | `52,5 ms` / `53,2 ms` par frame | **Livré v1** *(précision berceau vide réel inconnue ; brevet US 2024/0193809 à signaler à l'encadrant)* |
| **Posture 2D** (`kpts_ckpt.pth`, 4 classes) | Poids des auteurs (`ostadabbas/Infant-Posture-Estimation`), évalué par nous | Code : licence non clarifiée (README : « non-commercial only ») ; Poids : licence non clarifiée | **Non** (`epoch=399, acc=87.0` = score `validate100` GT → **optimiste, non indépendante**) | `Accuracy = 72,0 %` (`74,2 %` sur valides), **rappel « ventre » (`Prone`, `n=41`) = `65,9 %`** (`27/41`, `69,2 %` sur valides) ; borne sup. avec bbox GT + `flip=True` : `86,0 %` / `Prone 90,2 %` | `2,1 ms` / `0,5 ms` par frame | **Livré v1 avec réserves majeures** *(classe `"cote"` absente — ne rien déduire de son absence en fusion)* |

### Pôle 2 — Visage

| Composant | Source des poids | Licence | Jeu indépendant | Métrique principale (config livrée) | Latence machine de dev (GPU / CPU) | Statut |
|---|---|---|---|---|---|---|
| **68 repères faciaux** (`hrnet-r90jt.pth`, ≠ MMInfant HF) | Poids des auteurs (`ostadabbas/Infant-Facial-Landmark`), évalué par nous | Code : MIT (`license`) ; Poids : licence non clarifiée (datasets README : « non-commercial ») | **Oui** (`InfAnFace Test`, `200` img, `0` chevauchement `Train 210`) | `NME = 5,36 %` (Common `4,56 %`, Challenging `5,90 %`, `FR@10% = 2,5 %`) vs adulte `13,64 %` ; **ROI pose `full_frame` : `12 %` `IoU < 0,10`, `5 %` nez hors boîte, `41 %` `valid=False` (non corrigé en v1)** | `139,5 ms` / `186,0 ms` par frame (`97,9 / 181,6 ms` isolé) | **Livré v1** *(ROI pose fragile non corrigée en v1 ; **aucun modèle d'expressions faciales**)* |
| **Visage couvert** (règle heatmap `< 0,170`) | Règle simple sans poids (calibrée `InfAnFace Train` uniquement) | Interne (sur `hrnet-r90jt.pth`) | **Partiel** (occlusions synthétiques sur `InfAnFace Test`, **non validé sur données réelles**) | Occlusions opaques nez+bouche : rappel `100,0 %`, FP `0,0 %` (`0/200`) ; bouche seule `4,0 %` ; naturelles partielles `0/28` | Inclus (`< 0,1 ms`) | **Prototype synthétique uniquement** *(aucune précision clinique revendiquée)* |

### Pôle 3 — Fréquence respiratoire

| Composant | Source des poids | Licence | Jeu indépendant | Métrique principale (config livrée) | Latence machine de dev (GPU / CPU) | Statut |
|---|---|---|---|---|---|---|
| **Estimateur spectral figé** (`old_band_fb_smooth3`, ROI centrale 50 %, [`configs/respiration_v1.yaml`](../configs/respiration_v1.yaml)) | Aucun poids appris (Farneback `112×112` + PCA + FFT) | Code interne | **Oui** (LOGO imbriqué 6 / 5 folds ; équivalence pipeline `99,69 %` sur folds 1–3) | `MAE fold = 2,82 ± 2,18`, `MAE poolé = 3,26` (`ΔMAE = −0,445` `[−0,722 ; −0,155]` sur 6 folds ; `−0,935` `[−1,380 ; −0,530]` sur 5 folds hors S013), bat const. `3/6`, repli `61,3 %` | `1 310,6 ms` (GPU run) / `1 257,8 ms` (CPU run) par fenêtre `30 s` | **Signal secondaire, 30 s d'historique requis, ne déclenche pas d'alerte seul** *(ROI pose non validée en LOGO)* |
| **DeepPhys** (`DeepPhys_Deep_Body_best.pth`, optionnel hors défaut) | **Poids des auteurs (`michaelwwan/air-400`), non évalué de façon indépendante** | Code : MIT (`LICENSE`) ; Poids : licence non clarifiée | **Non** (pli de CV et sujets non documentés → critère d'arrêt appliqué) | **Non rapportée** (aucun score indépendant) | `93,9 ms` GPU (300 fr) + `DeepFlow` `66,7 ms/paire` (`Farneback` `1,9 ms/paire`) | **Optionnel non validé indépendamment** |

---

## 2. État détaillé, résultats défavorables conservés et limites v1

- **Respiration (`old_band_fb_smooth3`)** :
  - **Configuration versionnée** : [`configs/respiration_v1.yaml`](../configs/respiration_v1.yaml) (SHA-256 : `db548dfc95ab383f8670638f3d5d15a14e929803e39bde385f5463cad091b2eb`) : ROI centrale 50 % (`roi_box_xywh=None`), `conf_threshold = 0,60`, `oob_energy_max = 0,030060` (normalisation `1:1` avec LOGO, ratio médian `1,0000`), `fallback_median_bpm = 22,5953` (médiane des `2 568` fenêtres de référence). *Seuils calibrés sur toutes les données disponibles ; l'estimation indépendante reste celle du LOGO imbriqué (`ΔMAE −0,445 / −0,935`).*
  - **Équivalence pipeline / LOGO (Folds 1–3, `640` fenêtres)** : accord exact `valid` et `fallback_used` = **`99,69 %` (`638/640`)**, écart moyen `rate_bpm = 0,0026` resp/min (`2` fenêtres limites sur Fold 3 dues à la précision `float16` du cache vs `float32` live et `flow[0]=0` pour `s > 0`).
  - **Limites conservées** : ne bat la constante que sur **`3/6` folds** (`GRP_AIR125_S05` `0,84` vs `2,73` ; `GRP_APR08` `1,06` vs `2,39` ; `GRP_S09_APR18` `6,41` vs `8,27` ; mais pire sur `GRP_AIR125_S02` `1,38` vs `1,06`, `GRP_JAN16` `4,11` vs `3,15`, `GRP_S013_JUN` `3,14` vs `3,05`), repose sur **`61,3 %` de repli** (`93,7 %` sur `GRP_S09_APR18`), et son Pearson poolé 6 folds contient zéro (`+0,168`, `IC95 % [−0,033 ; +0,335]`) à cause des harmoniques `×2` sur `GRP_S013_JUN` (`80 %` des erreurs `> 10` resp/min).
  - **Résultats négatifs antérieurs conservés** : bande adaptative + sous-harmonique `f → f/2` (critère d'arrêt atteint : `ΔMAE = +0,520` sur les 5 folds indépendants sans repli ; `−0,022` `[−0,260 ; +0,256]` avec repli), moyenne spatiale 4 s (`Pearson = +0,003`), `MobileNetV3-Small + GRU` abandonné (`MAE = 5,369` sur `GRP_JAN16`), détection de pauses inutilisable (`FP/h = 959,7`, rappel `0 %` à `FP/h ≤ 30`).
- **Posture (`mobile_fidip.pth` + `kpts_ckpt.pth`)** :
  - **Sans boîte corps annotée (`full_frame`, `flip=False`, config livrée)**, l'AP chute de `80,19 %` (borne sup. bbox GT + `flip=True`) à **`43,77 %`** et le rappel « ventre » de `90,2 %` à **`65,9 %` (`27/41`)** — chiffre lui-même **optimiste et non indépendant** car `kpts_ckpt.pth` contient `epoch=399, acc=87.0` (`= validate100` GT).
  - **Garde-fou sans bébé** (calibré sur `SyRIP train600` + moitié calibration `94` négatifs, évalué hors-échantillon sur la moitié réservée `93` négatifs avec dossiers sujets AIR disjoints) : faux positifs hors-échantillon = **`4/93 (4,3 %)`** (`0/25` berceau vide synth., `0/25` bruit, `2/25 = 8,0 %` textures, `2/18 = 11,1 %` arrière-plans AIR `AIR_125/S03`, `AIR_125/S04`, `AIR_400/S01` ; l'ancien chiffre `2,7 %` était in-sample), sans perte de rappel « ventre » sur `validate100` (`97/100` valides). **Ces négatifs sont synthétiques ou limités ; la précision réelle en berceau vide reste inconnue.**
  - **Classe « côté » absente** : pour un bébé sur le côté, le classifieur renvoie forcément l'une des 4 classes existantes (`dos`/`ventre`/`autre_assis`/`autre_debout`). **La fusion ne doit pas déduire de risque d'une absence de `"cote"`.**
- **Visage (`hrnet-r90jt.pth`)** :
  - **ROI visage dérivée de la pose en `full_frame` (non corrigé en v1)** : `12 %` (`12/100`) `IoU < 0,10`, `5 %` nez hors boîte, `41 %` `visage.valid = False` sur `SyRIP validate100`.
  - **Visage couvert** : validé uniquement sur occlusions synthétiques (`0/28` sur occlusions naturelles partielles d'`InfAnFace Test`), **non validé sur données réelles**. **Aucun modèle d'expressions faciales.**
- **Confidentialité & local** : aucun appel réseau dans `src/nannycare/` ni `scripts/run_v1_pipeline.py` ; `.gitignore` exclut `data/`, `third_party/`, `artifacts*/`, `reports*/`, `*.mp4`, `*.hdf5`, `*.npy`, `*.pt`, `*.pth`.

---

## 3. Alerte et simulation (`alerts_v0`, simulation 600 s, échantillon 12 clips AIR, rapport matinal)

- **Module d'alerte minimale** ([`src/nannycare/alerts_v0.py`](../src/nannycare/alerts_v0.py) + [`configs/alerts_v0.yaml`](../configs/alerts_v0.yaml), **SHA-256** `7f61eda778e4298d1e2a415fa7e1db7adf11c6aa4a6f6d9ef386186d02b1e724`) : fonction pure `records → events`, seuils arbitraires hors code (à valider avec l'équipe et l'encadrant), zéro image sauvegardée. **La fusion complète reste du ressort du module de fusion de l'équipe ; `alerts_v0` est une version minimale compatible avec lui.**
- **Simulation `600 s` (`seed=42`, [`configs/scenarios_v0.yaml`](../configs/scenarios_v0.yaml), [`scripts/simulate_night.py`](../scripts/simulate_night.py))** :
  - *Segments synthétiques injectés* (`3` ventre `SyRIP`, `3` visage couvert `InfAnFace` occlusion synthétique, `1` `SIGNAL_PERDU` frames noires) : **`6 / 7` détectés, `1` manqué** (`youtube-38.png`, `visage.valid=False`) ; délais : ventre `ATTENTION +7,0 s` / `URGENT +20,0 s` (`3/3`), visage couvert `URGENT +13,0 s` et `+7,0 s` (`2/3`), `SIGNAL_PERDU +60,0 s` (`1/1`). **Ces segments montrent l'intégration, pas la qualité de détection ; les occlusions synthétiques utilisent le même procédé que la calibration de la règle (résultat circulaire).**
  - *Latences machine de dev (séparées du délai de persistance)* : `frame → décision` = **`120,6 ms` moy (`202,7 ms` p95)** + `alerts_v0` **`0,012 ms`/frame** ; chaîne complète hors respiration **`135,2 ms` moy (`226,5 ms` p95)** ; avec fenêtre respiration `30 s` **`1 785,9 ms` moy (`1 872,7 ms` p95)** — *NON mesuré sur cible embarquée*.
- **Échantillon fixe de `12` clips AIR réels (`seed=42`, `12/15` dossiers sujets, `725,6 s = 0,2016 h`, écrit clip par clip)** : **`3/12` clips déclenchent** (`4` épisodes / `6` événements : `4` `ATTENTION`, `2` `URGENT`, tous `posture_ventre`, `0` `SIGNAL_PERDU`), soit **`19,85` épisodes/h** (`29,77` év./h) ; segments exportés sans frame dans `artifacts_air/metrics/step2_air_real_fp_segments.csv` (`AIR_400/S10/20.mp4`, `AIR_125/S03/011.mp4`, `AIR_125/S05/009.mp4`) pour relecture humaine locale. **Échantillon de 12 clips, taux d'alertes non fiable statistiquement ; une alerte sur un clip réel n'est pas forcément fausse, aucune étiquette de posture n'existe.** *(Audit complet 374 clips arrêté avant le 1er palier d'écriture : `0` clip écrit en CSV/JSONL.)*
- **Rapport matinal local** : généré sans image par [`scripts/morning_report.py`](../scripts/morning_report.py) → [`reports_air/morning_report_sim_v0.md`](../reports_air/morning_report_sim_v0.md) (avec section automatique « Non mesuré ou non fiable » et mention fixe *prototype académique, pas un dispositif médical, aucune interprétation clinique*).
- **Limites explicites de l'alerte v0** : **alertes non validées sur de vraies urgences** ; **domaine IR non évalué** en posture/visage ; **rappel ventre `65,9 %` optimiste et non indépendant** (`kpts_ckpt.pth` `epoch=399, acc=87.0`) ; **limite connue berceau vide statique `60 s`** (si un faux positif persistant `ventre >= 0,70` dure `60 s`, `alerts_v0` déclenche `ATTENTION` à `+7 s` puis `URGENT` à `+20 s`) ; classe `"cote"` absente et aucun modèle d'expressions faciales.

---

## 4. Démonstration de 5 minutes, application web locale et scénarios de secours

- **Démonstration 5 minutes (`data/demo_5min/`, Phase 2–6)** :
  - *Sélection écrite avant inférence* ([`docs/demo5min_selection.md`](demo5min_selection.md), sonde 60 s `seed=42` sur 10 séquences RGB `AIR_125` + `AIR_400`) : **`AIR_125/S01/001.mp4 .. 005.mp4`** (`1920×1080`, `15 fps`, RGB, HDF5 `15 Hz`, meilleure part `posture.valid ET visage.valid = 10/60 = 16,67 %`). **Séquence choisie parce que les modèles y produisent des sorties exploitables, non représentative.**
  - *Scénario versionné* ([`configs/demo5min.yaml`](../configs/demo5min.yaml)) : `300,0 s`, `4` coupures AIR explicites à `60, 120, 180, 240 s` (sans fondu, mémoire respiratoire remise à zéro), aucune injection ne chevauchant une coupure.
  - *Export complet vérifié par [`scripts/demo_preflight.py`](../scripts/demo_preflight.py) (`ok = true`)* :
    - Vidéo demandée sans flou par l'utilisateur (`--no-blur` explicite) : `data/demo_5min/demo_5min_NON_FLOUTE.mp4` (`1280×720`, `15,0 fps`, H.264, `4 500` frames = `300,0 s`, `0` audio, `20,25 Mo`) — **strictement locale, ne pas diffuser publiquement**. *(Par défaut sans `--no-blur`, `export_demo5min.py` produit `demo_5min.mp4` floutée avec repli obligatoire.)*
    - Journal `data/demo_5min/journal.json` (`300` records `1 Hz`, `1 500` `pose_5hz` et `face_5hz`, `1 125` `motion_signal_4hz`, `events == recalcul alerts_v0`) : `posture.valid = 89,33 %`, `visage.valid = 17,67 %`, `respiration.valid = 3,33 %`.
    - Injections (`5` événements `alerts_v0`) : `ch2_visage_couvert` **manquée** (`missed = true`, limite D4 conservée et affichée en rouge), `ch4_ventre_simule` **détectée** (`ATTENTION +7,0 s`, `URGENT +20,0 s`), `ch6_images_gelees` (`respiration.valid = False`, zéro alerte respiratoire seule ; la frame statique classée `ventre` déclenche `ATTENTION`/`URGENT` `posture_ventre` marquées `non_injectee = true`), plus `1` `ATTENTION posture_ventre` non injectée à `38,0 s`.
    - Latences machine de dev (`cuda`, RTX 3060) : `frame → décision = 168,46 ms` moy (`240,76 ms` p95), fenêtre respiration `1 633,16 ms` (**non mesuré sur cible embarquée**).
  - *Application web locale (`127.0.0.1` uniquement, zéro CDN, zéro police externe)* : [`scripts/run_demo_app.py`](../scripts/run_demo_app.py) (`Starlette` ASGI + `Uvicorn` + WebSocket `/ws/replay`, horloge = vidéo, interpolation 5 Hz, 5 vues dont Rapport du matin Markdown local et Modèles & licences, mode présentation `1920×1080`, polices `>= 18 px`, raccourcis `Espace`/`F`/`R`/`N`, guide [`docs/demo_runbook.md`](demo_runbook.md)). Mode utilisé : **relecture synchronisée du journal par WebSocket** (pas de mode direct GPU).
  - *Diagnostic du squelette (Étape 1) et corrections d'affichage seules (Étape 2, `journal.json` SHA-256 `59414b8f…` et `alerts_v0` inchangés)* :
    - Seuils d'affichage figés dans [`configs/demo5min.yaml`](../configs/demo5min.yaml) (`display`, SHA-256 `6cd7ddcd…`) **avant** diagnostic : `min_keypoint_score_reliable = 0,30`, `max_interp_jump_frac_w = 0,15`, `cut_guard_sec = 1,5 s`, `interp_drift_alert_frac_w = 0,03`, `reliable_points_only_default = true`.
    - Diagnostic sur 30 instants (`t = 5, 15, …, 295 s`, planches `(a)|(b)|(c)` dans `data/demo5min/_review/sheets/` via [`scripts/diagnose_pose_overlay.py`](../scripts/diagnose_pose_overlay.py)) : `0/30` à `<= 1,5 s` d'une coupure ; `0/30` dérive `> 3 %` aux instants exacts 5 Hz mais **`7/30` aux mi-intervalles (`t + 0,1 s`, jusqu'à `21,54 %`)** ; **`440/1 499` transitions 5 Hz (`29,4 %`) sautent de `> 15 %` de largeur** ; `8` transitions traversent une coupure et `6` un chapitre ; pose `full_frame` faible (`23/30` valides, confiance moy **`0,1753`**, moy **`0,93/17`** points `>= 0,30`, `0/30` avec `>= 6` points `>= 0,30`).
    - Alignement synthétique (3 tailles de fenêtre) : **avant** correction `2,83 px` (`16:9`), **`81,01 px (12,66 %)`** (`non-16:9` large `960×360`), **`46,01 px (7,19 %)`** (`non-16:9` haut `640×540`) ; **après** correction (`computeVideoContentRect` hors bandes noires `object-fit: contain`) : **`0,73 px` (`0,08 %`)**, **`0,73 px` (`0,11 %`)**, **`0,80 px` (`0,13 %`)**.
    - Part de poses plausibles (évaluation humaine, `n = 30`) : **en attente de saisie manuelle par 2 membres de l'équipe** dans `data/demo5min/_review/review_pose.csv` (sans colonne alertes ; calcul par [`scripts/score_pose_review.py`](../scripts/score_pose_review.py) ; limites : échantillon `n = 30` sur une seule séquence `AIR_125/S01`, non représentatif, appréciation visuelle subjective).
    - Corrections d'affichage uniquement : blocage de l'interpolation aux coupures/chapitres et sur sauts `> 15 %`, os dessinés uniquement si deux extrémités `>= 0,30` (case « Points fiables seulement » cochée par défaut), mention « Pose : confiance X » sur la carte Posture et « Squelette = sortie brute du modèle, des erreurs sont possibles. » sous la vidéo. *(Variante optionnelle ROI berceau fixe Étape 3 non lancée — en attente d'accord.)*
  - *Nettoyage & modèles actifs* : [`docs/cleanup_report.md`](cleanup_report.md) (`8,96 Go` libérés, `MobileNetV3-Small + GRU` archivé dans `archive/`), [`docs/models_in_use.md`](models_in_use.md) (aucun composant AGPL actif, brevet US 2024/0193809 à porter à l'encadrant).
- **Scénarios courts de secours conservés (`data/demo/scenario_1/` `60 s` et `data/demo/scenario_2/` `155 s`, vidéos floutées)** :
  - *Règles de sélection et schéma JSON* : [`docs/demo_assets_selection.md`](demo_assets_selection.md).
  - *Scénario 1 (`60,0 s`)* : `AIR_400/S02/1.mp4` (`demo.mp4` `0,907 Mo`, flou Laplacien min `99,08 %`, `posture.valid = 60/60`, `visage.valid = 0/60` IR, `0` alerte).
  - *Scénario 2 (`155,0 s`, `simule=true`)* : `test82.jpg`, `google-36.png`, `youtube-38.png` (manqué conservé), frames noires (`demo.mp4` `1,075 Mo`, flou Laplacien min `92,70 %`, `6` événements = recalcul `alerts_v0`).

---

## 5. Ce qui manque pour une v2 validée
1. **Détecteur de nourrisson libre de licence AGPL-3.0** pour fournir une vraie boîte corps/visage en conditions réelles (combler l'écart `full_frame` vs bbox GT en posture et les `12 %` d'échec ROI visage), et **vraies données de berceau vide** pour valider le garde-fou de présence.
2. **Classe « côté »** et **ré-évaluation indépendante de la posture** (hors `validate100` potentiellement vu par `kpts_ckpt.pth`), plus **données réelles d'occlusions faciales** (couverture/drap) pour valider la règle « visage couvert ».
3. **Respiration** : résolution de l'harmonique `×2` sans couper les fréquences rapides (`GRP_S09_APR18`), validation LOGO d'une ROI thoracique dédiée, et **mesure de latence chaîne complète (`< 2 s`) sur matériel embarqué cible**.
4. **Points juridiques à soumettre à l'encadrant (sans conclusion juridique)** : brevet **US 2024/0193809 A1**, licence **AGPL-3.0** d'Ultralytics (hors chemin par défaut en v1), licences non clarifiées / README « non-commercial only » sur FiDIP, Posture et les poids tiers.

---

## 6. Sortie réelle de `python -m pytest -v` (copiée verbatim, 2026-12-09)

```text
============================= test session starts =============================
platform win32 -- Python 3.11.9, pytest-9.1.1, pluggy-1.6.0
rootdir: C:\Users\aicha\Documents\01_Studies\projects\nannycare
configfile: pyproject.toml
testpaths: tests
plugins: anyio-4.12.1, Faker-40.12.0
collected 91 items

tests\test_air400_deepphys_adapter.py ..s                                [  3%]
tests\test_air_real_loader.py ......                                     [  9%]
tests\test_alerts_sim_morning_v0.py .......                              [ 17%]
tests\test_alignment.py ...........                                      [ 29%]
tests\test_contract.py ...                                               [ 32%]
tests\test_demo5min_and_app.py ............                              [ 46%]
tests\test_demo_export_v0.py .....                                       [ 51%]
tests\test_masks.py .......                                              [ 59%]
tests\test_protocol_and_baseline.py ...                                  [ 62%]
tests\test_spectral_flow.py ....                                         [ 67%]
tests\test_splits.py .......                                             [ 74%]
tests\test_v1_modules_and_integrity.py .................s                [ 94%]
tests\test_windowing.py .....                                            [100%]

============================== warnings summary ===============================
tests/test_v1_modules_and_integrity.py: 45 warnings
  C:\Users\aicha\Documents\01_Studies\projects\nannycare\third_party\Infant-Pose-Estimation\lib\core\inference.py:63: PendingDeprecationWarning: the matrix subclass is not the recommended way to represent matrices or deal with linear algebra (see https://docs.scipy.org/doc/numpy/user/numpy-for-matlab-users.html). Please adjust your code to use regular ndarray.
    derivative = np.matrix([[dx],[dy]])

tests/test_v1_modules_and_integrity.py: 45 warnings
  C:\Users\aicha\Documents\01_Studies\projects\nannycare\third_party\Infant-Pose-Estimation\lib\core\inference.py:64: PendingDeprecationWarning: the matrix subclass is not the recommended way to represent matrices or deal with linear algebra (see https://docs.scipy.org/doc/numpy/user/numpy-for-matlab-users.html). Please adjust your code to use regular ndarray.
    hessian = np.matrix([[dxx,dxy],[dxy,dyy]])

tests/test_v1_modules_and_integrity.py: 90 warnings
  C:\Users\aicha\AppData\Local\Programs\Python\Python311\Lib\site-packages\numpy\matrixlib\defmatrix.py:70: PendingDeprecationWarning: the matrix subclass is not the recommended way to represent matrices or deal with linear algebra (see https://docs.scipy.org/doc/numpy/user/numpy-for-matlab-users.html). Please adjust your code to use regular ndarray.
    return matrix(data, dtype=dtype, copy=False)

tests/test_v1_modules_and_integrity.py::test_posture_classifier_output_format
tests/test_v1_modules_and_integrity.py::test_pipeline_default_respiration_roi_is_central_50pct
  C:\Users\aicha\AppData\Local\Programs\Python\Python311\Lib\site-packages\torch\nn\modules\module.py:1736: UserWarning: Implicit dimension choice for softmax has been deprecated. Change the call to include dim=X as an argument.
    return self._call_impl(*args, **kwargs)

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
================ 89 passed, 2 skipped, 182 warnings in 50.09s =================
```

*(Les `2` tests ignorés (`skipped`) sont : `tests/test_air400_deepphys_adapter.py::test_adapter_pretrained_checkpoint_loads_and_runs` — poids optionnels `DeepPhys_Deep_Body_best.pth` et `yolov8m.pt` supprimés en Phase 0 — et `tests/test_v1_modules_and_integrity.py::test_respiration_pipeline_matches_logo_evaluation_on_real_windows` — caches `data/processed_air/cache/` et `optical_flow_112/` de `8,38 Go` supprimés en Phase 0. Un traceback `Windows fatal exception: access violation` dans `pyarrow/__init__.py` apparaît sur stderr lors de l'import de `pandas`, sans faire échouer aucun test — code de sortie `0`.)*

<!-- THIRD_PARTY:START -->

## Composants tiers (poids des auteurs, évalués par nous — jamais « notre modèle »)

_Généré par `scripts/register_third_party.py` le 2026-12-04T23:10:42+00:00 à partir de `configs/third_party_manifest.json` (aucun hash saisi à la main)._

### Poids

| Composant | URL exacte | Date (UTC) | Taille (Mo) | SHA-256 | Licence code | Licence poids | Remarque |
|---|---|---|---:|---|---|---|---|
| DeepPhys_Deep_Body_best.pth (AIR-400) | https://coe.northeastern.edu/Research/AClab/AIR-400/Model%20Checkpoints/DeepPhys_Deep_Body_best.pth | 2026-11-27T14:00:40+00:00 | 16.39 | `66e21247cce4f71056e500b9d67b1f1053f8df3c351abf75823f31d9294da4f8` | MIT (LICENSE du depot, © 2025 snowclipsed) | Licence non clarifiee (non precisee sur la page des checkpoints ; code sous MIT) | Poids des auteurs, non evalue de facon independante (pli de validation croisee non documente) |
| yolov8m.pt (detecteur de corps) | https://coe.northeastern.edu/Research/AClab/AIR-400/ROI%20Detectors/yolov8m.pt | 2026-11-27T14:00:46+00:00 | 52.14 | `5d4a90cdc7a21786cc59cd19778e9eafff836df9e2da32524737c7ee6efe4fe5` | AGPL-3.0 (Ultralytics) | AGPL-3.0 (poids Ultralytics heberges par les auteurs d'AIR-400) | Non charge par defaut en v1 ; a signaler a l'encadrant (AGPL-3.0) |
| yolov8n-face.pt (detecteur de visage) | https://coe.northeastern.edu/Research/AClab/AIR-400/ROI%20Detectors/yolov8n-face.pt | 2026-11-27T14:00:48+00:00 | 6.39 | `d545bf1add5aa736a4febac4f4f9245a6d596cd0fe70d5d57989fe0cb9e626ca` | Licence non clarifiee | Licence non clarifiee (origine non documentee dans le README d'AIR-400) | Non charge par defaut en v1 ; ne pas utiliser sans clarification de la licence |
| kpts_ckpt.pth (posture 2D, 4 classes) | https://github.com/ostadabbas/Infant-Posture-Estimation/blob/1bd704333a4a0b2f10dd1eec10658a69778d7d8e/ckpts/2D_pose_based_model/kpts_ckpt.pth | 2026-12-03T22:58:47+00:00 | 0.06 | `91420b810b9e40ab4bcb596e0fc1ab8f0e23dfc7c39880823a62c4fead19a048` | Licence non clarifiee (aucun fichier LICENSE ; README : « non-commercial only ») | Licence non clarifiee (aucun fichier de licence pour les poids ; README depot : « non-commercial only ») | Classes : Supine, Prone, Sitting, Standing (pas de classe « cote ») ; checkpoint contient epoch=399, acc=87.0 |
| kpts_ckpt.pth (posture 3D, 4 classes) | https://github.com/ostadabbas/Infant-Posture-Estimation/blob/1bd704333a4a0b2f10dd1eec10658a69778d7d8e/ckpts/3D_pose_based_model/kpts_ckpt.pth | 2026-12-03T22:58:47+00:00 | 0.07 | `f4cfd0842567e7b7267376ca041ad4e93f02038ddb3c7aa0fe2b516f4fa68100` | Licence non clarifiee (aucun fichier LICENSE ; README : « non-commercial only ») | Licence non clarifiee (aucun fichier de licence pour les poids ; README depot : « non-commercial only ») | Necessite des poses 3D (HW-HuP) : hors perimetre v1 |
| yolo11n-pose.pt (YOLO11n-Pose COCO, comparaison) | https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11n-pose.pt | 2026-12-03T23:15:26+00:00 | 6.26 | `869e83fcdffdc7371fa4e34cd8e51c838cc729571d1635e5141e3075e9319dc0` | AGPL-3.0 (Ultralytics) | AGPL-3.0 (Ultralytics) | Alternative de repli COCO, utilisee uniquement en comparaison (etape 1) |
| hrnet_fidip.pth (FiDIP, HRNet-W48) | https://drive.google.com/uc?id=19tBMoVS8wTza7VqVfPc6KBQ_POPAEIqb | 2022-01-13T22:25:25+00:00 | 255.35 | `bfbf9df225674614652d5dbdd066daf71c9b9d7f3c31976b7ed33bb96af55d07` | Licence non clarifiee (aucun fichier LICENSE ; README : « non-commercial only ») | Licence non clarifiee (aucun fichier de licence pour les poids ; README depot : « non-commercial only ») | Dossier officiel : https://drive.google.com/drive/folders/108P-1SnTqaj3xNtjYZ1o7T8z6UvUYuiC |
| mobile_fidip.pth (FiDIP, Pose-MobileNet) | https://drive.google.com/uc?id=1aHaBwO3XBYtFXI7cDMRIzMWRffIJzrQU | 2022-01-13T22:29:02+00:00 | 16.67 | `bd0b7548b1f1158f0a8a97d022305547343c835e7d4027727a978d2d7a4cbca1` | Licence non clarifiee (aucun fichier LICENSE ; README : « non-commercial only ») | Licence non clarifiee (aucun fichier de licence pour les poids ; README depot : « non-commercial only ») | Dossier officiel : https://drive.google.com/drive/folders/108P-1SnTqaj3xNtjYZ1o7T8z6UvUYuiC |
| hrnet-r90jt.pth (InfAnFace, modele infantile) | https://drive.google.com/uc?id=1hWW6rd5wmUAhXekmDh9ds0p8tvh-rPsv | 2026-01-09T14:41:52+00:00 | 39.13 | `d35fd8d6f9129524d08c5f5e9cb72efff7845d3004bd6553061a53a9fb4f498f` | MIT (fichier `license`, © 2022 Sarah Ostadabbas) | Licence non clarifiee (aucun fichier de licence pour les poids ; code sous MIT, datasets README : « non-commercial ») | Dossier officiel : https://drive.google.com/drive/folders/1sSBXbRmYWVQ3cOF-qNN7aSWRE_L02EYh |
| hrnet.pth (HRNet de reference, 300-W, ACLab) | https://drive.google.com/uc?id=1X_87ILeLKeg-IvEYb5LTB5lHataOo4jG | 2026-01-09T14:42:03+00:00 | 39.13 | `4f5621f87ac60f6b208a5a1ecca5516141973af48d1e7889eb4ac9e1b009865f` | MIT (fichier `license`, © 2022 Sarah Ostadabbas) | Licence non clarifiee (aucun fichier de licence pour les poids ; code sous MIT, datasets README : « non-commercial ») | Dossier officiel : https://drive.google.com/drive/folders/1sSBXbRmYWVQ3cOF-qNN7aSWRE_L02EYh |

### Dépôts de code (commit figé)

| Dépôt | URL | Commit | Licence |
|---|---|---|---|
| air-400 | https://github.com/michaelwwan/air-400 | `eacd771cbb1acdd2091ab4c7610582f421a899fa` | MIT (fichier LICENSE) |
| Infant-Pose-Estimation | https://github.com/ostadabbas/Infant-Pose-Estimation | `a76b4f418107b8d3548d9779e94702e2508fbef1` | Licence non clarifiee (aucun fichier LICENSE ; README : « non-commercial only ») |
| Infant-Posture-Estimation | https://github.com/ostadabbas/Infant-Posture-Estimation | `1bd704333a4a0b2f10dd1eec10658a69778d7d8e` | Licence non clarifiee (aucun fichier LICENSE ; README : « non-commercial only ») |
| Infant-Facial-Landmark | https://github.com/ostadabbas/Infant-Facial-Landmark-Detection-and-Tracking | `329abb24a858e3591d2b63f3bc0f3f5f41ac0b56` | MIT (fichier license) |

### Jeux de données d'évaluation

| Jeu | URL | Licence |
|---|---|---|
| SyRIP | https://coe.northeastern.edu/Research/AClab/SyRIP/ | Licence non clarifiee (README : non-commercial only, condition ACLab) |
| InfAnFace | https://coe.northeastern.edu/Research/AClab/InfAnFace/InfAnFace.zip | Licence non clarifiee (README : non-commercial only, condition ACLab) |

### Points à signaler à l'encadrant (aucune conclusion juridique)

- **Ultralytics (YOLO) : licence AGPL-3.0.** Paquet installé : AGPL-3.0 (v8.4.220). Utilisé par le détecteur de corps `yolov8m.pt` d'AIR-400.
- **Demande de brevet US 2024/0193809 A1** (« Infant 2D pose estimation and posture detection system », Northeastern University, inventeurs S. Ostadabbas, X. Huang, N. Fu, S. Liu), portant sur le système de pose et de posture du bébé (FiDIP / classification de posture). Existence confirmée par recherche web ; statut (délivré ou non) non vérifié par nous.
- **Dépôts FiDIP et posture** : aucun fichier de licence ; README « non-commercial purpose only ».
- **`yolov8n-face.pt`** : origine et licence non documentées.
- **Exclu volontairement** : `MMInfant-HRNet-R90JT` (Hugging Face), réentraînement différent de celui des auteurs.

<!-- THIRD_PARTY:END -->
