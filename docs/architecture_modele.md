# Architecture du modèle — MobileNetV3-Small + GRU

```mermaid
flowchart LR
    X["(B,T,C,H,W)"] --> R["reshape (B·T,C,H,W)"] --> MB["MobileNetV3-Small features + avgpool → 576"] --> G["GRU (hidden 128)"]
    G --> M[motion_head → 2 logits]
    G --> D[dynamics_head → amplitude, vitesse, trajectoire]
    G --> RR["rate_head → resp/min dans [10,90] (sigmoïde bornée)"]
    G --> A[activity_head → logit]
    G --> W["wave_head → signal resp. (T)"]
```

- **1ʳᵉ convolution adaptée** pour 1 canal (IR / luminance) ou 4 canaux (RGB+IR) : moyenne des poids pré-entraînés répliquée.
- **Perte multi-tâches** : CE (mouvement) + SmoothL1 (dynamique standardisée, fréquence en unités de 10 resp/min, forme d'onde) + BCE (activité). La perte de fréquence est masquée sur les fenêtres sans référence exploitable ; la perte « mouvement » est mise à 0 sans étiquettes (`AIR_125` + `AIR_400` actuels).
- **Fine-tuning** : `model.pretrained: true` (poids ImageNet, téléchargement requis), `freeze_backbone`, `unfreeze_last_blocks(n)` pour un dégel progressif. Les poids pré-entraînés ne sont pas utilisés dans les configs factices/échantillon (hors-ligne).
- **Reproductibilité** : seeds fixes, config YAML, `DataLoader` avec générateur seedé.

## Export embarqué — État réel

| Format | État actuel | Reste à faire |
|---|---|---|
| Quantification dynamique INT8 (`Linear` + `GRU`) | **Implémenté et vérifié** (CPU) | Les convolutions restent FP32 ; quantification statique avec calibration à faire si besoin de réduire encore la latence |
| TorchScript (`torch.jit.trace`) | **Implémenté et vérifié** (parité < 1e-4) | — |
| ONNX (`torch.onnx.export`) | **Codé mais non exécuté** (`onnx` absent hors-ligne) | Installer `onnx` + `onnxruntime`, exécuter et valider la parité |
| TFLite | **Non implémenté** | Conversion `ONNX → TFLite` (ex. `onnx2tf`) et benchmark sur cible embarquée |

## Mesures produites (`evaluation_report.md`)

Précision / rappel / F1 (mouvement si étiquettes disponibles sinon `N/A`, activité respiratoire), erreur de fréquence respiratoire vs référence HDF5 `peaks_ibi` (MAE, RMSE, ≤ 3 et ≤ 5 resp/min, Pearson), MAE de dynamique, latence d'inférence (moyenne, p50, p95, p99) et délai pire cas face au budget d'alerte de 2 s.
