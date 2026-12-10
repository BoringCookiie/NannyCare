# Runbook d'enregistrement — Démonstration NANNYCARE (5 minutes)

> **Usage** : prototype académique strictement local (`127.0.0.1`). Ne pas diffuser publiquement de vidéo non floutée ; vérifier les licences des jeux de données avant toute mise en ligne (voir [README.md](../README.md) et [docs/models_in_use.md](models_in_use.md)).

---

## 1. Checklist pré-enregistrement

- [ ] **Vérification pré-vol** : exécuter `python scripts/demo_preflight.py` et vérifier `"ok": true`.
- [ ] **Environnement calme** : couper les notifications système (Windows *Ne pas déranger*), fermer les onglets/applications inutiles et débrancher les alertes messagerie.
- [ ] **Affichage** : passer l'écran en `1920×1080` (échelle 100 %), navigateur en **plein écran** (`F`), vérifier que la police est lisible (`>= 18 px`) et qu'aucune barre de favoris n'apparaît.
- [ ] **Lancement du serveur local** :
  ```powershell
  python scripts/run_demo_app.py
  ```
  Ouvrir `http://127.0.0.1:8765/` (le bandeau confirme `Simulation : relecture d'un fichier` et `WS : synchronisé`).
- [ ] **Répétition complète** : tester une fois les raccourcis clavier avant d'enregistrer :
  - `Espace` : lecture / pause (le curseur se masque automatiquement après `2,5 s` en lecture)
  - `F` : plein écran
  - `R` : revenir à `00:00`
  - `N` : passer au chapitre suivant
- [ ] **Secours** : les scénarios courts `data/demo/scenario_1/` (`60 s`) et `data/demo/scenario_2/` (`155 s`) restent disponibles si besoin (`python scripts/run_demo_app.py --data-dir data/demo/scenario_2`).

---

## 2. Fil conducteur chapitre par chapitre (ce qu'il faut dire)

| Temps | Chapitre | Points clés à dire à l'oral |
|---|---|---|
| `0:00 – 2:02` | **1. Séquence réelle AIR-125 RGB** (`clips 001–002 + début 003`, coupures à `1:00` et `2:00`) | Présenter l'architecture 100 % locale (`127.0.0.1`), sans cloud ni AGPL. Expliquer que les **3 modèles de vision sont des poids publics importés** (pose `mobile_fidip`, posture `kpts_ckpt`, visage `hrnet-r90jt`), non entraînés sur AIR, et que la **respiration est une méthode classique non apprise** (`old_band_fb_smooth3`, 30 s d'historique, signal secondaire qui ne déclenche jamais seul). Montrer la remise à zéro de la respiration à la coupure `1:00` (sans fondu). Mentionner les limites visibles : classe « côté » absente, détection visage intermittente en `full_frame` (limite D4), éventuelles alertes non injectées affichées honnêtement. |
| `2:02 – 2:42` | **2. Injection — Visage couvert (`SIMULÉ`)** | Expliquer que le patch opaque nez+bouche est appliqué sur les frames originales **avant** l'inférence (les modèles tournent sur la scène modifiée). Préciser explicitement que ce test est **circulaire** avec la calibration de la règle visage couvert et non validé sur de vraies couvertures. Si la détection reste manquée faute de `visage.valid`, assumer et montrer le bandeau rouge « Condition injectée manquée » (limite D4 non masquée). |
| `2:42 – 3:02` | **3. Retour au flux réel** (coupure à `3:00`) | Montrer la disparition du filigrane `SIMULÉ`, la coupure explicite à `3:00`, et les deux indicateurs géométriques bouche/yeux en rappelant qu'ils sont **expérimentaux, non validés sur nourrissons, et qu'il n'existe aucun modèle d'expressions faciales**. |
| `3:02 – 3:42` | **4. Injection — Position ventre (`SIMULÉ`)** | Image `SyRIP validate100/test82.jpg` + bruit léger : montre l'intégration de la chaîne complète jusqu'à `alerts_v0` (`ATTENTION` après persistance 8/10 s, puis `URGENT` après 20 s) et le calcul du délai réel. Rappeler que cela démontre l'intégration, pas la qualité réelle (rappel ventre `65,9 %` optimiste). |
| `3:42 – 4:02` | **5. Retour au flux réel** (coupure à `4:00`) | Retour à l'état réel sur le clip `004` puis coupure `4:00`. |
| `4:02 – 4:32` | **6. Injection — Images gelées (`SIMULÉ`)** | Frames figées : la respiration devient non fiable / non estimée, et **aucune alerte n'est déclenchée seule** par la respiration (règle stricte de signal secondaire). |
| `4:32 – 5:00` | **7. Fin réelle + pages Rapport du matin & Modèles/Licences** | Basculer brièvement sur l'onglet **Alertes** (délais réels, simulé vs non injectée), **Rapport du matin** (généré localement sans image, section « Non mesuré ou non fiable », export Markdown) et **Modèles et licences** (SHA-256, absence d'AGPL, brevet US 2024/0193809 à porter à l'encadrant). Conclure : prototype académique local, pas un dispositif médical. |
