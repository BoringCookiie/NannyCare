# NANNYCARE — Prototype local 3 pôles (Posture, Visage, Fréquence respiratoire)

Prototype académique **100 % local** (`127.0.0.1` uniquement, sans cloud, sans télémétrie, sans composant AGPL-3.0 actif).

- **Chaîne par défaut livrée (v1)** :
  - **Pose 2D** : `mobile_fidip.pth` (poids publics des auteurs FiDIP, évalué par nous) + garde-fou présence.
  - **Posture 2D** : `kpts_ckpt.pth` (`Supine`/`Prone`/`Sitting`/`Standing`, **classe « côté » absente**).
  - **Visage (68 repères)** : `hrnet-r90jt.pth` (poids publics InfAnFace) + règle heuristique « visage couvert » (sans poids, non validée sur données réelles ; **aucun modèle d'expressions faciales**).
  - **Fréquence respiratoire** : `old_band_fb_smooth3` (**méthode classique non apprise**, flux optique Farneback + PCA + FFT, ROI centrale 50 %, signal secondaire nécessitant 30 s d'historique, ne déclenche jamais d'alerte seul).
  - **Alertes minimales** : `alerts_v0` (`configs/alerts_v0.yaml`, compatible avec le futur module de fusion de l'équipe).
  - *(Le réseau `MobileNetV3-Small + GRU` a été abandonné et archivé dans `archive/mobilenet_gru/` ; DeepPhys et YOLO/AGPL sont désactivés et absents de la chaîne par défaut.)*

---

## Installation (dépendances épinglées)
Python `3.11.9` (testé avec PyTorch `2.5.1+cu121`, RTX 3060) :
```powershell
pip install -r requirements.txt
```
*(Note technique : l'application web locale utilise `starlette==1.7.0` + `uvicorn==0.53.0` + `websockets==16.0` directement, car `fastapi==0.110.0` est incompatible avec `starlette>=1.0`.)*

---

## Lancement de la démonstration web locale (5 minutes)

```powershell
# 1. Verification pre-vol (SHA-256, duree 300 s, 1280x720 15 fps, 127.0.0.1 uniquement, zero CDN)
python scripts/demo_preflight.py

# 2. Lancer l'application web locale (ecoute strictement sur 127.0.0.1:8765)
python scripts/run_demo_app.py
# Puis ouvrir : http://127.0.0.1:8765/
# Raccourcis presentation : Espace (lecture/pause), F (plein ecran), R (debut), N (chapitre suivant)

# 3. Secours (scenarios courts 60 s et 155 s floutes)
python scripts/run_demo_app.py --data-dir data/demo/scenario_1
python scripts/run_demo_app.py --data-dir data/demo/scenario_2
```

### Autres commandes utiles
```powershell
# Exporter la demonstration 5 minutes (floutee par defaut ; --no-blur opt-in uniquement pour usage prive local)
python scripts/export_demo5min.py --device cuda

# Executer le pipeline v1 CLI sur une video locale
python scripts/run_v1_pipeline.py --video data/air_raw/AIR_400/S02/1.mp4 --output out.json --device cuda

# Lancer la suite de tests complete
python -m pytest -v
```

---

## Documentation clé
- État livré v1 : [docs/etat_v1.md](docs/etat_v1.md)
- Modèles actifs, licences & SHA-256 : [docs/models_in_use.md](docs/models_in_use.md) · [configs/third_party_manifest.json](configs/third_party_manifest.json)
- Sélection et schéma démo 5 min : [docs/demo5min_selection.md](docs/demo5min_selection.md) · [configs/demo5min.yaml](configs/demo5min.yaml)
- Guide d'enregistrement : [docs/demo_runbook.md](docs/demo_runbook.md)
- Rapport d'évaluation complet : [reports_air/evaluation_report.md](reports_air/evaluation_report.md)
- Plan & rapport de nettoyage : [docs/cleanup_plan.md](docs/cleanup_plan.md) · [docs/cleanup_report.md](docs/cleanup_report.md)
- Contrat d'interface : [docs/interfaces_v1.md](docs/interfaces_v1.md)

---

## Confidentialité, licences et limites
- **Prototype académique local uniquement** : pas un dispositif médical, aucune interprétation clinique.
- **Sécurité des données** : `.gitignore` exclut `data/`, `third_party/`, `artifacts*/`, `reports*/`, `*.mp4`, `*.hdf5`, `*.npy`, `*.pt`, `*.pth`. Ne rien pousser ni synchroniser dans un cloud.
- **Licences des jeux de données (`AIR-125`/`AIR-400`, `SyRIP`, `InfAnFace`)** : non commerciales ou non clarifiées (certaines images d'`InfAnFace` proviennent du web). **Ne pas publier les vidéos de démonstration en ligne** (en particulier toute version `*_NON_FLOUTE.mp4` produite avec `--no-blur`) sans vérification préalable des conditions de chaque jeu.
- **Propriété intellectuelle** : demande de brevet **US 2024/0193809 A1** (Northeastern University, pose/posture FiDIP) à porter à la connaissance de l'encadrant (sans conclusion juridique). Aucun composant AGPL-3.0 n'est chargé par défaut.
