# Audit empirique des archives réelles `AIR_125.zip` et `AIR_400.zip`

> Audit effectué en lecture seule par `h5py` + `PyAV` sur **100 % des 400 fichiers HDF5** et sur les flux MP4 des deux archives (`AIR_125.zip` + `AIR_400.zip`), qui sont **utilisées conjointement** dans `configs/air400_real.yaml`, `configs/air400_real_sample.yaml` et `scripts/extract_air_datasets.py`.

---

## 1. Inventaire complet des 18 dossiers (`AIR_125` + `AIR_400`)

| Source / Dossier | MP4 racine | HDF5 | Longueurs `respiration` | FPS vidéo | Durée MP4 | Modalité visuelle | Dates caméra (`nooie_*`) | Projet VIA / CSV | Statut local |
|---|---:|---:|---|---:|---:|---|---|---|---|
| `AIR125_S01` | 21 | 21 | 600, 900 (`== n_frames`) | 15,0 / 10,0 | 60,0 s | RGB | `20230116-095602` | — | Exploitable |
| `AIR125_S02` | 15 | 15 | 600, 900 (`== n_frames`) | 10,0 / 15,0 | 60,0 s | near-IR | `20230406-205635` | — | Exploitable |
| `AIR125_S03` | 19 | 19 | 540, 600 (`== n_frames`) | 9,997 / 10,0 | 54,0–60,0 s | near-IR | `20230408-142057` | — | Exploitable |
| `AIR125_S04` | 25 | 25 | 600 (`== n_frames`) | 10,0 | 60,0 s | near-IR | `20230418-093259` | — | Exploitable |
| `AIR125_S05` | 19 | 19 | 600, 900 (`== n_frames`) | 15,0 / 10,0 | 60,0 s | RGB | `20230513-130034` | — | Exploitable |
| `AIR125_S06` | **0** | 10 | 1800–1852 | — | — | — | Liens YouTube (`xlsx`) | — | **Non exploitable (sans MP4)** |
| `AIR125_S07` | **0** | 11 | 1658–1710 | — | — | — | Liens YouTube (`xlsx`) | — | **Non exploitable (sans MP4)** |
| `AIR125_S08` | **0** | 5 | 1791–1822 | — | — | — | Liens YouTube (`xlsx`) | — | **Non exploitable (sans MP4)** |
| `AIR400_S01` | 20 | 20 | 600 | 10,0 | 60,9–61,2 s | IR | `20230116-194037` | `S03_1` | Exploitable |
| `AIR400_S02` | **60** | **40** | 600 | 10,0 | 60,8–61,0 s | IR | `20230409-195731` | `S08_1` | Exploitable (**20 MP4 orphelins**) |
| `AIR400_S03` | 10 | 10 | 600 | 10,0 | 60,8 s | IR | `20230418-212407` | CSV `S09_1` | Exploitable |
| `AIR400_S04` | 25 | 25 | 600 | 10,0 | 60,8 s | IR | `20230419-231642` | CSV `S09_2` / `S05_2` | Exploitable |
| `AIR400_S05` | 45 | 45 | 600 | 10,0 | 60,8 s | IR | `20230604-231329` | `S013_1` | Exploitable |
| `AIR400_S06` | 50 | 50 | 600 | 10,0 | 60,8 s | IR | `20230605-000334` | `S013_2` | Exploitable |
| `AIR400_S07` | 25 | 25 | 600 | 15,0 | 60,3 s | RGB | `20230605-074556` | `S013_3` | Exploitable |
| `AIR400_S08` | 20 | 20 | 600 | 10,0 | 60,8 s | IR | `20230606-005332` | `S013_4` | Exploitable |
| `AIR400_S09` | 20 | 20 | 600 | 10,0 | 60,8 s | IR | `20230613-000032` | `S013_5` | Exploitable |
| `AIR400_S10` | 20 | 20 | 600 | 10,0 | 60,8 s | IR | `20230614-000319` | `S013_6` | Exploitable |

- **Résolution vidéo** : `1080 × 1920` (H × W) sur tous les flux mesurés.
- **Écart de périmètre à communiquer à l'équipe** : sur les **18 dossiers** / **400 HDF5** annoncés, seuls **15 dossiers vidéo** (**374 paires locales MP4 + HDF5** : `99` dans `AIR_125/S01–S05` + `275` dans `AIR_400/S01–S10`) sont exploitables localement. `AIR_125/S06–S08` (26 HDF5) renvoient vers YouTube (`s06-s07-s08-yt-links.xlsx`) et `AIR_400/S02` comporte 20 MP4 sans HDF5 (rejetés automatiquement à l'étape 2 Nettoyage).
- Fichiers parasites filtrés automatiquement par `scripts/extract_air_datasets.py` et `src/nannycare/data/index.py` : `__MACOSX/`, `._*`, `.DS_Store`, `original_videos/`, `split_videos/`, `vis_output/`, `*.png`.

---

## 2. Preuve des fréquences HDF5 et anatomie du signal `respiration`

### Preuve de la fréquence d'échantillonnage (mesurée, non supposée)
- **`AIR_400.zip` (275/275 fichiers HDF5)** :
  - `respiration.shape == (600,)` sur **275/275** fichiers, **0 NaN**.
  - Comparaison directe des pics HDF5 de `AIR_400/S05/out/1.hdf5` (`[49, 76, 136, 153, 178, 200, 225]`) aux timestamps humains du CSV VIA correspondant (`[4.985, 7.635, 13.668, 15.304, 17.820, 20.070, 22.549]` s) : correspondance exacte `idx = floor(t_sec * 10)`.
  - **Conclusion prouvée** : `fs_hz = 10,000 Hz` exact sur `[0, 60)` s (les `0,3–1,2` s supplémentaires en fin de MP4 au-delà de `60,0` s ne sont pas annotées).
- **`AIR_125.zip` (99/99 paires locales `S01–S05`)** :
  - `len(respiration) == n_video_frames` sur **99/99** enregistrements (**0 écart**), avec `900` (15 fps), `600` (10 fps) ou `540` (9,997 fps), y compris les deux longueurs au sein d'un même dossier (`S01`, `S02`, `S05`).
  - **Conclusion prouvée** : `fs_hz == video_fps` exact par enregistrement (`n_samples / video_duration_sec`).

### Anatomie du signal & justification de la référence `peaks_ibi`
- Dans les deux archives, `respiration` est un **train d'impulsions respiratoires lissé par une gaussienne** ($\sigma = 2$ échantillons, hauteur de pic $\frac{1}{\sqrt{2\pi}\cdot 2} \approx 0{,}1995$).
- Sur les 125 fichiers d'`AIR_125` (qui contiennent aussi la clé `impulse`), `find_peaks` retrouve les impulsions exactes (écart moyen `0,06` pic, max `1` au bord).
- Plage de fréquence IBI médiane mesurée sur les 275 fichiers d'`AIR_400` : **14,8 à 50,0 resp/min** (médiane **22,2 resp/min**).
- Une FFT sur une fenêtre de 4 s n'offre qu'une résolution de `0,25 Hz = 15 resp/min`, inutilisable sur une plage de 15–40 resp/min. La référence a donc été remplacée par **`peaks_ibi`** (`detect_breath_peaks` + `window_resp_rate_from_peaks` dans `src/nannycare/signal_utils.py`) : détection des pics sur le signal HDF5 complet avec raffinement parabolique sub-échantillon et moyenne pondérée des intervalles inter-respiratoires (IBI) sur une fenêtre centrée (`12 s` en réel), offrant une résolution continue **< 0,5 resp/min**.

---

## 3. Arbitrage anti-fuite (`subject_alias_map`) : 15 dossiers locaux → 6 groupes sujets

Le croisement des dates caméra (`nooie_YYYYMMDD-HHMMSS`), des identifiants VIA (`S03_1`, `S08_1`, `S09_1/2`, `S013_1..6`) et de la **corrélation visuelle normalisée** entre premiers frames (niveaux de gris `160×90` sur les 15 dossiers extraits) confirme des recoupements forts entre dossiers :

- **`AIR400_S05` à `AIR400_S10`** (`S013_1..S013_6`, 4–14 juin 2023) : `S05↔S06 = 0,846`, `S05↔S09 = 0,808`, `S06↔S09 = 0,786`, `S09↔S10 = 0,706`, `S05↔S08 = 0,620` (et `S07` jour RGB a son max avec `S05 = 0,40`).
- **`AIR125_S04` + `AIR400_S03` + `AIR400_S04`** (18–19 avril 2023, `S09_1`/`S09_2`) : `AIR400_S03↔AIR400_S04 = 0,732`, `AIR125_S04↔AIR400_S03 = 0,720`, `AIR125_S04↔AIR400_S04 = 0,618`.
- **`AIR125_S01` + `AIR400_S01`** (16 janvier 2023, à 10 h d'écart) et **`AIR125_S03` + `AIR400_S02`** (8–9 avril 2023, à 29 h d'écart, corr `0,513`) : regroupés par prudence anti-fuite.

| Groupe sujet (`subject_id`) | Dossiers regroupés | Paires locales | Justification |
|---|---|---:|---|
| `GRP_JAN16` | `AIR125_S01`, `AIR400_S01` | 41 | Même jour (`20230116`, 10 h d'écart), précaution anti-fuite |
| `GRP_AIR125_S02` | `AIR125_S02` | 15 | Session isolée (`20230406`, corr max `0,36`) |
| `GRP_APR08` | `AIR125_S03`, `AIR400_S02` | 59 | Jours consécutifs (`20230408`–`09`), corr `0,513` |
| `GRP_S09_APR18` | `AIR125_S04`, `AIR400_S03`, `AIR400_S04` | 60 | Même jour / nuit suivante (`20230418`–`19`), VIA `S09_1/2`, corr `0,72`–`0,73` |
| `GRP_AIR125_S05` | `AIR125_S05` | 19 | Session isolée (`20230513`, corr max `0,31`) |
| `GRP_S013_JUN` | `AIR400_S05` .. `AIR400_S10` | 180 | VIA `S013_1..6`, 4–14 juin 2023, corr jusqu'à `0,846` |

Ce mapping conservateur est activé (`subject_mapping_validated: true`) dans `configs/air400_real.yaml` et `configs/air400_real_sample.yaml` (split `4 train / 1 val / 1 test` sur les 6 groupes, zéro fuite inter-sessions ; il pourra être desserré uniquement si les auteurs confirment formellement que deux sessions regroupées correspondent à deux nourrissons distincts).

---

## 4. Sécurité des données & état honnête d'avancement

- **Sécurité / RGPD** : le dossier n'est pas initialisé en dépôt Git (aucun commit, aucun push, aucune synchro cloud). `.gitignore` exclut explicitement `data/`, `artifacts*/`, `reports*/`, `*.mp4`, `*.hdf5`, `*.h5`, `*.zip`, `*.npy`, `*.npz`, `*.pt`, `*.onnx`, `*.tflite`, `*.xlsx`.
- **Terminé (ossature technique)** : pipeline 8 étapes, chargeur conjoint `AIR_125` + `AIR_400`, référence respiratoire fine `peaks_ibi`, verrou anti-fuite sur le split, modèle MobileNetV3-Small + GRU, quantification dynamique INT8 (`Linear` + `GRU`), export TorchScript, 47 tests unitaires.
- **Acté pour la v1** :
  - Contrat d'interface Vidéo figé en **v1.0.0** pour les 4 pôles (`4 Hz`, fenêtre `4 s` / `16` frames, stride `1 s`, `224×224`, `ir` 1 canal, budget `< 2 s`).
  - Mapping anti-fuite `subject_alias_map` arbitré et validé (`15` dossiers locaux → `6` groupes sujets).
  - Étiquettes de mouvement anormal : classification supervisée désactivée (`N/A`) en v1 ; évaluation sur respiration + dynamique non supervisée jusqu'à annotation clinique.
  - Masques ROI : repli `full_frame` en v1 ; branchement du masque/bbox d'un autre pôle (détection nourrisson) prévu en v2.
  - Périmètre dataset v1 : `AIR_125/S06–S08` exclus (liens YouTube uniquement) → **374 paires locales** (`15` dossiers / `6` groupes), écart vs 18 sujets acté.
- **Reste à exécuter (technique)** :
  - Extraction complète locale (`data/air_raw`) + entraînement et évaluation complète sur les 374 paires (`AIR_125 + AIR_400`).
  - Exécution effective de l'export ONNX (`onnx`/`onnxruntime` absents hors-ligne) et conversion TFLite + quantification statique des convolutions.
