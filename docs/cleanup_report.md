# Rapport de nettoyage — Phase 0 (exécuté et vérifié)

> **Date** : 2026-12-09  
> **Plan validé** : [docs/cleanup_plan.md](cleanup_plan.md) — Lots **A** (archivage), **B1** (caches frames + flux optique), **B2** (dossiers `dummy`/`sample`), **C** (7 poids tiers hors chemin par défaut), et caches Python/pytest pré-autorisés. Lot **B3** (`16,85 Mo` : `cleaned_hdf5/`, `aligned/`, CSVs/JSONs) conservé comme recommandé.

---

## 1. Synthèse des actions effectuées

| Lot | Action | Nombre d'éléments | Volume |
|---|---|---:|---:|
| Caches Python/pytest (`__pycache__`, `.pytest_cache`) | **Supprimé** | `18` dossiers | **`1,075 Mo`** |
| **Lot A** — Code `MobileNetV3-Small + GRU`, scripts remplacés, anciens runs `dummy`/`sample` | **Archivé** dans `archive/` | `19` fichiers/dossiers | `0,123 Mo` (conservés sans perte) |
| **Lot B1** — `data/processed_air/cache/` + `data/processed_air/optical_flow_112/` | **Supprimé** (régénérables) | `2` dossiers | **`8 579,28 Mo`** |
| **Lot B2** — `data/air_sample/`, `data/processed_air_sample/`, `data/processed/`, `data/dummy_raw/` | **Supprimé** (régénérables) | `4` dossiers | **`235,46 Mo`** |
| **Lot C** — `7` poids tiers hors chemin par défaut (`hrnet_fidip.pth`, `yolov8m.pt`, `hrnet.pth`, `DeepPhys_Deep_Body_best.pth`, `yolov8n-face.pt`, `yolo11n-pose.pt`, `kpts 3D`) | **Supprimé** (re-téléchargeables via `configs/third_party_manifest.json`) | `7` fichiers | **`358,33 Mo`** |
| **Total libéré sur disque** | — | `31` suppressions | **`9 174,14 Mo` (~`8,96 Go`)** |

### Correctif technique nécessaire après archivage
- `src/nannycare/pipeline/step6_compatibility.py` importait encore `build_model` depuis `nannycare.training.trainer` (archivé dans `archive/mobilenet_gru/training/`). Cet import a été remplacé par `_contract_dummy_outputs(...)` afin de conserver intacte la validation du contrat Pôle 3 sans dépendre du réseau `MobileNetV3-Small + GRU` abandonné.

---

## 2. Vérification de non-régression

### 2.1. Pipeline v1 réel sur un clip AIR (`scripts/run_v1_pipeline.py`)
- Commande : `python scripts/run_v1_pipeline.py --video data/air_raw/AIR_400/S02/1.mp4 --max-sec 35 --device cuda --output <scratch>/cleanup_smoke_v1.json`
- Résultat : **code de sortie `0`**, **`36` enregistrements** produits sur `cuda` (pose `82,1 ms`, posture `3,3 ms`, visage `183,3 ms`, fenêtre respiration `2 268,2 ms` sur machine de dev).

### 2.2. Suite `python -m pytest -v` (copiée verbatim)

```text
============================= test session starts =============================
platform win32 -- Python 3.11.9, pytest-9.1.1, pluggy-1.6.0
rootdir: C:\Users\aicha\Documents\01_Studies\projects\nannycare
configfile: pyproject.toml
testpaths: tests
plugins: anyio-4.12.1, Faker-40.12.0
collected 79 items

tests\test_air400_deepphys_adapter.py ..s                                [  3%]
tests\test_air_real_loader.py ......                                     [ 11%]
tests\test_alerts_sim_morning_v0.py .......                              [ 20%]
tests\test_alignment.py ...........                                      [ 34%]
tests\test_contract.py ...                                               [ 37%]
tests\test_demo_export_v0.py .....                                       [ 44%]
tests\test_masks.py .......                                              [ 53%]
tests\test_protocol_and_baseline.py ...                                  [ 56%]
tests\test_spectral_flow.py ....                                         [ 62%]
tests\test_splits.py .......                                             [ 70%]
tests\test_v1_modules_and_integrity.py .................s                [ 93%]
tests\test_windowing.py .....                                            [ 100%]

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
================ 77 passed, 2 skipped, 182 warnings in 39.20s =================
```

*(Les `2` tests `skipped` sont attendus et voulus : `test_adapter_pretrained_checkpoint_loads_and_runs` suite à la suppression des poids optionnels DeepPhys/YOLO, et `test_respiration_pipeline_matches_logo_evaluation_on_real_windows` suite à la suppression des caches `8,38 Go`.)*
