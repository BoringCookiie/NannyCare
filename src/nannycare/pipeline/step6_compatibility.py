"""Etape 6 - Compatibilite : chargeur + modele + payload face au contrat v0."""
from __future__ import annotations

import torch
from torch.utils.data import DataLoader

from ..contract import (build_pole3_payloads, check_contract_consistency, spec_from_contract,
                        validate_input_batch, validate_model_outputs, validate_pole3_payload)
from ..data.dataset import WindowedAIR400Dataset
from .common import save_report


def _contract_dummy_outputs(batch_size: int, num_frames: int, num_classes: int, rate_range: tuple[float, float]) -> dict:
    """Sortie synthetique conforme au contrat Pole 3 (le reseau MobileNetV3-Small+GRU a ete archive)."""
    mid_bpm = 0.5 * (float(rate_range[0]) + float(rate_range[1]))
    return {
        "motion_logits": torch.zeros((batch_size, num_classes), dtype=torch.float32),
        "motion_dynamics": torch.zeros((batch_size, 3), dtype=torch.float32),
        "resp_rate_bpm": torch.full((batch_size,), mid_bpm, dtype=torch.float32),
        "resp_activity_logit": torch.zeros((batch_size,), dtype=torch.float32),
        "resp_waveform": torch.zeros((batch_size, num_frames), dtype=torch.float32),
    }


def run_compatibility(cfg: dict, contract: dict, reports: dict) -> dict:
    spec = spec_from_contract(contract)
    errors = [f"contrat: {e}" for e in check_contract_consistency(contract)]
    ds = WindowedAIR400Dataset(cfg, contract, "train")
    if len(ds) == 0:
        errors.append("partition train vide")
    else:
        x, tgt, meta = next(iter(DataLoader(ds, batch_size=min(2, len(ds)))))
        errors += validate_input_batch(x, tgt, contract)
        out = _contract_dummy_outputs(x.shape[0], spec.window_frames, spec.num_classes, spec.rate_range)
        errors += validate_model_outputs(out, x.shape[0], spec.window_frames, spec.num_classes)
        for p in build_pole3_payloads(out, meta, 0.0, contract):
            errors += validate_pole3_payload(p, contract)
    report = {"step": "compatibility", "contract_version": spec.version, "passed": not errors, "errors": errors,
              "spec": {"window_frames": spec.window_frames, "stride_frames": spec.stride_frames,
                       "resolution": list(spec.resolution), "channels": spec.channels, "modality": spec.modality}}
    save_report(cfg, "compatibility", report)
    return report
