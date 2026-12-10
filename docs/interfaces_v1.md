# Interface commune v1 — Sorties horodatées pour le module de fusion

> **Périmètre** : ce document définit le format JSON produit par [`scripts/run_v1_pipeline.py`](../scripts/run_v1_pipeline.py) à destination du **module de fusion** (géré par un autre membre de l'équipe).  
> **Règles absolues** :
> 1. **Aucune fusion ni aucun seuil d'alerte** n'est implémenté dans ce pipeline.
> 2. **Toutes les sorties** portent un booléen `valid` et un score de confiance (`confiance` / `confidence`).
> 3. Si `valid == false`, le module de fusion **ne doit pas utiliser** la prédiction correspondante.
> 4. **Module respiration : signal secondaire, 30 s d'historique requis, ne déclenche pas d'alerte seul.**

---

## 1. Schéma d'une entrée horodatée (par instant d'analyse)

Chaque entrée de la liste `records` du JSON de sortie correspond à un instant `timestamp` (en secondes depuis la première frame de la vidéo) :

```json
{
  "timestamp": 30.0,
  "posture": {
    "classe": "dos",
    "classe_checkpoint": "Supine",
    "probabilites": {
      "Supine": 0.912,
      "Prone": 0.041,
      "Sitting": 0.038,
      "Standing": 0.009
    },
    "confiance": 0.912,
    "valid": true
  },
  "visage": {
    "reperes_68": [[123.4, 88.2], "... (68 paires [x, y] en pixels image source)"],
    "score_par_repere": [0.71, "... (68 flottants, pic de heatmap)"],
    "couvert": false,
    "confiance": 0.642,
    "valid": true
  },
  "respiration": {
    "rate_bpm": 26.4,
    "confidence": 0.785,
    "valid": true,
    "fallback_used": false
  }
}
```

---

## 2. Spécification détaillée par module

### 2.1 `timestamp`
- **Type** : `float` (secondes, monotone croissant, `0.0` = première frame).

### 2.2 `posture` (poids des auteurs : `mobile_fidip.pth` par défaut + `kpts_ckpt.pth`, évalués par nous)
| Champ | Type | Description |
|---|---|---|
| `classe` | `str` | Valeurs possibles : `"dos"` (`Supine`), `"ventre"` (`Prone`), `"autre_assis"` (`Sitting`), `"autre_debout"` (`Standing`), ou `"inconnue"` si `valid == false`. |
| `classe_checkpoint` | `str \| null` | Classe brute du checkpoint (`"Supine"`, `"Prone"`, `"Sitting"`, `"Standing"`, ou `null` si invalide). |
| `probabilites` | `dict[str, float]` | Probabilités normalisées (somme = `1.0`) pour chacune des 4 classes du checkpoint. |
| `confiance` | `float` | Probabilité maximale dans `[0, 1]` (`0.0` si `valid == false`). |
| `valid` | `bool` | `false` si image vide/floue, garde-fou de présence rejeté (calibré sur `SyRIP train600` + négatifs synthétiques/limités ; précision réelle en berceau vide inconnue), ou moins de 6 articulations corps valides. |

> **Classe « côté » absente (écart structurel)** : `kpts_ckpt.pth` n'a que 4 classes (`Supine`, `Prone`, `Sitting`, `Standing`). Pour un nourrisson couché sur le côté, le classifieur applique un `Softmax` sur ces 4 classes et renvoie forcément l'une d'entre elles (`"dos"`, `"ventre"`, `"autre_assis"` ou `"autre_debout"`), **jamais `"cote"`**. **Recommandation pour la fusion : ne jamais déduire de risque ni d'absence de risque à partir de l'absence d'une classe `"cote"`.**  
> **Réserve évaluation posture** : `kpts_ckpt.pth` contient `epoch=399, acc=87.0` (score sur `validate100` en keypoints GT) ; la précision posture sur `validate100` est donc optimiste, non indépendante.  
> **Point juridique (sans conclusion)** : demande de brevet **US 2024/0193809 A1** sur le système de pose et de posture du bébé (à porter à la connaissance de l'encadrant).

### 2.3 `visage` (poids des auteurs : `hrnet-r90jt.pth`, InfAnFace, évalué par nous)
| Champ | Type | Description |
|---|---|---|
| `reperes_68` | `list[list[float]]` | `68` coordonnées `[x, y]` (format Multi-PIE / 300-W) en pixels de l'image source. Liste de `68` paires `[0.0, 0.0]` si `valid == false`. |
| `score_par_repere` | `list[float]` | `68` scores (pics de heatmap par repère). |
| `couvert` | `bool` | Règle simple : `true` si `valid == true` et moyenne des pics sur nez (`27..35`) + bouche (`48..67`) `< 0,170` (seuil calibré sur `InfAnFace Train` + occlusions synthétiques). **Validation sur occlusions synthétiques, non validé sur données réelles ; aucune précision clinique revendiquée.** |
| `confiance` | `float` | Moyenne des pics de heatmap sur les 68 repères, bornée dans `[0, 1]`. |
| `valid` | `bool` | `false` si image vide/floue, boîte visage introuvable depuis la pose, ou confiance visage trop faible. |

> **Limites v1 documentées (non corrigées en v1)** :
> - **ROI visage dérivée de la pose en `full_frame`** (`SyRIP validate100`) : `12 %` (`12/100`) ont `IoU < 0,10` vs boîte tête GT, `5 %` (`5/100`) laissent le nez GT hors boîte, et `41 %` (`41/100`) renvoient `visage.valid = false` *(non corrigé en v1)*.
> - **Expressions faciales** : **aucun modèle d'expressions faciales** n'est utilisé ni revendiqué.

### 2.4 `respiration` (`old_band_fb_smooth3` figé par défaut ; option `DeepPhys_Deep_Body_best.pth`)
> **Politique d'usage** : **signal secondaire, 30 s d'historique requis, ne déclenche pas d'alerte seul.**  
> **ROI par défaut** : **zone centrale 50 %** (`resp_roi_mode="central_50pct"`, `roi_box_xywh=None`), identique à l'évaluation LOGO imbriquée (`ΔMAE = −0,445` sur 6 folds / `−0,935` sur 5 folds hors `GRP_S013_JUN`). La variante `resp_roi_mode="pose_body_unvalidated"` (ROI corps dérivée de la pose) est une option explicite **non validée en LOGO**.  
> **Configuration versionnée** : seuils lus depuis `configs/respiration_v1.yaml` (SHA-256 : `db548dfc95ab383f8670638f3d5d15a14e929803e39bde385f5463cad091b2eb` ; `conf_threshold = 0,60`, `oob_energy_max = 0,030060`, `fallback_median_bpm = 22,5953`). *Seuils calibrés sur toutes les données disponibles ; l'estimation indépendante reste celle du LOGO imbriqué (`ΔMAE −0,445 / −0,935`).*  
> **Option DeepPhys** : `DeepPhys_Deep_Body_best.pth` : **poids des auteurs, non évalué de façon indépendante** (pli de CV non documenté).

| Champ | Type | Description |
|---|---|---|
| `rate_bpm` | `float \| null` | Fréquence respiratoire estimée en `resp/min` sur la fenêtre glissante (`30 s`), ou `null` avant qu'une fenêtre complète soit disponible / si entrée invalide. |
| `confidence` | `float` | Indice de confiance spectral dans `[0, 1]` (part d'énergie dans `±0,05 Hz` autour du pic). |
| `valid` | `bool` | **`false` signifie : ne pas utiliser `rate_bpm`** (fenêtre incomplète, confiance `< 0,60`, mouvement hors bande `> 0,030060`, ou image floue/vide). |
| `fallback_used` | `bool` | `true` si la règle de repli (dernière estimation fiable ou médiane d'entraînement `22,5953` resp/min lue depuis `configs/respiration_v1.yaml`) a été utilisée ou si la fenêtre est incomplète. |

---

## 3. Structure racine du fichier JSON produit par `scripts/run_v1_pipeline.py`

```json
{
  "schema_version": "nannycare_v1_common_interface",
  "video_path": "...",
  "fps_source": 15.0,
  "device": "cuda",
  "models_used": {
    "pose": "mobile_fidip.pth (poids des auteurs)",
    "posture": "kpts_ckpt.pth (poids des auteurs, 4 classes, sans classe cote)",
    "visage": "hrnet-r90jt.pth (poids des auteurs, couvert = regle synthetique)",
    "respiration": "spectral_old_band (old_band_fb_smooth3)"
  },
  "latency_dev_machine_ms": {
    "note": "Mesure sur machine de developpement, NON sur cible embarquee.",
    "lecture_frame": {"mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "n": 0},
    "pose": {"mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "n": 0},
    "posture_classifier": {"mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "n": 0},
    "visage": {"mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "n": 0},
    "respiration_window": {"mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "n": 0},
    "total_frame_step_no_resp": {"mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "n": 0},
    "total_step_with_resp_window": {"mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "n": 0}
  },
  "records": [ "... liste de dictionnaires horodates ..." ]
}
```

---

## 4. Schéma d'événement du module d'alerte minimale `alerts_v0` (`src/nannycare/alerts_v0.py`)

> **Positionnement architectural** : la **fusion complète reste du ressort du module de fusion de l'équipe** ; [`src/nannycare/alerts_v0.py`](../src/nannycare/alerts_v0.py) est une **version minimale compatible avec lui** (fonction pure `records -> events`, ne modifiant aucun modèle ni seuil des 3 pôles).  
> **Configuration versionnée** : [`configs/alerts_v0.yaml`](../configs/alerts_v0.yaml) (**SHA-256** : `7f61eda778e4298d1e2a415fa7e1db7adf11c6aa4a6f6d9ef386186d02b1e724`) — valeurs par défaut = **choix de conception arbitraires non optimisés**, à valider avec l'équipe et l'encadrant.  
> **Confidentialité** : **aucune image** ni tableau de pixels n'est présent dans les événements (uniquement chiffres et horodatages).

### 4.1 États et règles v0 (tous les seuils dans `configs/alerts_v0.yaml`)
- **États** : `NORMAL`, `ATTENTION`, `URGENT`, et état technique `SIGNAL_PERDU`.
- **Ventre (`posture_ventre`)** : `posture.valid == true`, `classe == "ventre"`, `confiance >= 0,70` sur `>= 8` des `10` dernières secondes → `ATTENTION` ; maintenu `>= 20 s` → `URGENT`. *(Pas de classe `"cote"` : aucune déduction de son absence.)*
- **Visage couvert (`visage_couvert`)** : `visage.valid == true` et `couvert == true` sur `>= 8` des `10` dernières secondes → `URGENT`. *(Règle validée sur occlusions synthétiques uniquement ; aucun modèle d'expressions faciales.)*
- **Respiration** : **ne déclenche jamais seule**. Si `respiration.valid == true` et qu'une alerte (`ATTENTION` ou `URGENT`) est active, `rate_bpm` est ajouté comme information (`respiration_rate_bpm_info`).
- **Perte de signal (`SIGNAL_PERDU`)** : `posture.valid == false` **ET** `visage.valid == false` pendant `>= 60 s` → événement technique `SIGNAL_PERDU` (**« rien détecté » ne signifie pas « tout va bien »**).
- **Limite connue** : aucune détection de scène figée — sur un berceau vide statique produisant un faux positif persistant `ventre >= 0,70` pendant `60 s`, `alerts_v0` déclenche `ATTENTION` (`+7 s`) puis `URGENT` (`+20 s`).

### 4.2 Schéma JSON d'un événement émis

```json
{
  "timestamp": 65.0,
  "fin_timestamp": 77.0,
  "duree_alerte_sec": 12.0,
  "niveau": "URGENT",
  "causes": ["posture_ventre"],
  "duree_persistance_sec": 20.0,
  "respiration_rate_bpm_info": 26.4,
  "valeurs_modules": {
    "posture": {"classe": "ventre", "confiance": 0.912, "valid": true},
    "visage": {"couvert": false, "confiance": 0.0, "valid": false},
    "respiration": {
      "valid": true,
      "confidence": 0.785,
      "fallback_used": false,
      "rate_bpm": 26.4,
      "role": "signal_secondaire_informatif_uniquement"
    }
  }
}
```

