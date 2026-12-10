# Identité des sujets & Périmètre des données (`AIR_125.zip` + `AIR_400.zip`)

> **Avertissement prioritaire (transparence scientifique)** : aucune des deux archives (`AIR_125.zip`, `AIR_400.zip`) ne contient de `README`, de table de correspondance sujet↔session, ni de confirmation des auteurs. **L'identité réelle du nourrisson ne peut donc être prouvée pour aucun des 6 groupes à partir des fichiers disponibles.** Tous les groupes sont explicitement marqués **`AMBIGU`** jusqu'à validation externe (auteurs du dataset ou vérification humaine visuelle).

---

## 1. Identité des sujets et construction des 6 groupes provisoires

### Comment les noms de groupes ont été construits
Les identifiants `GRP_JAN16`, `GRP_AIR125_S02`, `GRP_APR08`, `GRP_S09_APR18`, `GRP_AIR125_S05`, `GRP_S013_JUN` **ne viennent pas du dataset** : ils ont été construits heuristiquement par croisement de trois indices internes aux archives :
1. Les dates de capture présentes dans les noms de fichiers caméra (`nooie_YYYYMMDD-HHMMSS`) lus dans la clé HDF5 `filename` (`AIR_125`) et dans `original_videos/` (`AIR_400`).
2. Les noms de projets / exports VGG Image Annotator (`S03_1`, `S08_1`, `S09_1`, `S09_2`/`S05_2`, `S013_1`–`S013_6`) dans `AIR_400`.
3. La corrélation visuelle normalisée des premiers frames (`160×90`, niveaux de gris).

### Tableau de correspondance `groupe → dossiers → métadonnées → vidéos → statut`

| Groupe provisoire | Dossiers regroupés | Dates caméra `nooie_YYYYMMDD` | Projets VIA / CSV (`AIR_400`) | Paires MP4+HDF5 | Identité nourrisson | Preuve disponible |
|---|---|---|---|---:|---|---|
| `GRP_JAN16` | `AIR125_S01`, `AIR400_S01` | `20230116` (les deux) | `S03_1` | 41 (`21 + 20`) | **`AMBIGU`** | Même date caméra ; aucun README/table auteurs |
| `GRP_AIR125_S02` | `AIR125_S02` | `20230406`, `20230407` | — | 15 | **`AMBIGU`** | Caméra `nooie_*` commune aux autres dossiers ; identité non prouvée |
| `GRP_APR08` | `AIR125_S03`, `AIR400_S02` | `20230408`–`10` / `20230409` | `S08_1` | 59 (`19 + 40`) | **`AMBIGU`** | Date `20230409` chevauchante, corr `0,51` ; identité non prouvée |
| `GRP_S09_APR18` | `AIR125_S04`, `AIR400_S03`, `AIR400_S04` | `20230418`–`20` / `18` / `19` | `S09_1`, `S09_2` (`S05_2`) | 60 (`25 + 10 + 25`) | **`AMBIGU`** | Dates chevauchantes `20230418–19`, corr `0,72–0,73` ; identité non prouvée |
| `GRP_AIR125_S05` | `AIR125_S05` | `20230513`–`16` | — | 19 | **`AMBIGU`** | Caméra `nooie_*` commune ; identité non prouvée |
| `GRP_S013_JUN` | `AIR400_S05` .. `AIR400_S10` | `20230604`–`06`, `13`–`14` | `S013_1` .. `S013_6` | 180 (`45+50+25+20+20+20`) | **`AMBIGU`** | Même préfixe VIA `S013_x`, corr jusqu'à `0,85` ; lien éventuel avec les autres groupes non prouvé |

### Impossibilité de garantir l'absence de chevauchement entre groupes
- **Ce qui est garanti techniquement** : aucun dossier et aucune fenêtre n'apparaissent dans deux groupes ou deux splits.
- **Ce qui est IMPOSSIBLE à prouver avec les données disponibles** : les 15 dossiers locaux portent tous le préfixe caméra `nooie_2023...` sur 5 mois (janvier–juin 2023). Sans réponse des auteurs ou vérification visuelle humaine, **il est impossible d'exclure qu'un même nourrisson apparaisse dans deux groupes distincts** (ex. `GRP_APR08` et `GRP_S09_APR18`, ou plusieurs groupes issus du même babyphone).
- En conséquence, `subject_mapping_validated` est remis à `false` dans `configs/air400_real.yaml` et **aucun nouvel entraînement n'est lancé** tant que ce point n'est pas tranché.

---

## 2. Périmètre exact des données (`18` dossiers annoncés → `15` dossiers / `374` paires locales)

### Origine exacte des 374 paires MP4 + HDF5
- **Depuis `AIR_125.zip` (8 dossiers `S01`–`S08`, 125 HDF5)** :
  - **`99` paires locales** (`S01`: 21, `S02`: 15, `S03`: 19, `S04`: 25, `S05`: 19).
  - **`0` paire issue de `S06`–`S08`** : aucune vidéo n'a été téléchargée depuis le web ; `S06`–`S08` sont totalement absents des 374 paires.
- **Depuis `AIR_400.zip` (10 dossiers `S01`–`S10`, 275 HDF5)** :
  - **`275` paires locales** (`S01`: 20, `S02`: 40, `S03`: 10, `S04`: 25, `S05`: 45, `S06`: 50, `S07`: 25, `S08`: 20, `S09`: 20, `S10`: 20).
- **Total** : `99 + 275 = 374` paires locales MP4 + HDF5 réparties sur **15 dossiers** (regroupés provisoirement en **6 groupes `AMBIGU`**).

### Liste exhaustive des orphelins et traitement appliqué
| Archive / Dossier | Type d'orphelin | Nombre | Fichiers concernés | Traitement |
|---|---|---:|---|---|
| `AIR_125/S06` | HDF5 sans MP4 | 10 | `001.hdf5`..`010.hdf5` (liens YouTube dans `s06-s07-s08-yt-links.xlsx`) | Exclus à l'extraction (rejetés sinon à l'étape 2 Nettoyage) |
| `AIR_125/S07` | HDF5 sans MP4 | 11 | `101_01`..`101_11` (liens YouTube) | Exclus à l'extraction |
| `AIR_125/S08` | HDF5 sans MP4 | 5 | `103_02`..`103_06` (liens YouTube) | Exclus à l'extraction |
| `AIR_400/S02` | MP4 sans HDF5 | 20 | `41.mp4` .. `60.mp4` (aucun `out/41.hdf5`..`60.hdf5`) | Exclus à l'extraction (rejetés sinon à l'étape 2 Nettoyage) |
| `AIR_400/S01..S10` | Dossiers auxiliaires | — | `original_videos/`, `split_videos/`, `vis_output/`, `*.png`, `__MACOSX/`, `._*` | Filtrés automatiquement |

### Bilan des sujets (`18` annoncés vs pipeline)
- **Annoncés dans le descriptif** : `18` nourrissons (`400` vidéos).
- **Présents dans les archives** : `18` dossiers (`8` dans `AIR_125` + `10` dans `AIR_400`, `400` HDF5).
- **Manquants localement (`3` dossiers)** : `AIR_125/S06`, `AIR_125/S07`, `AIR_125/S08` (`26` HDF5 sans fichier MP4 local, uniquement des liens YouTube).
- **Exploitables techniquement dans le pipeline** : **`15` dossiers** (`374` paires), regroupés provisoirement en **`6` groupes `AMBIGU`** (le nombre réel de nourrissons distincts parmi ces 15 dossiers reste inconnu sans confirmation des auteurs).

---

## 3. Source de la référence respiratoire `peaks_ibi`
- La référence `peaks_ibi` est **dérivée exclusivement du signal `respiration` stocké dans les fichiers HDF5** (`10,000 Hz` mesuré sur `AIR_400`, `fs_hz == video_fps` sur `AIR_125`). Aucune autre source (ni vidéo, ni CSV externe) n'est utilisée pour construire la cible.
- Le découpage des fenêtres reste strictement conforme au contrat v1.0 (`4 s` / `16` frames, pas de `1 s` / `4` frames, `4 Hz`).
