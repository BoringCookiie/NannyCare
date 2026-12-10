"""Utilitaires communs aux etapes du pipeline."""
from __future__ import annotations

from ..config import processed_dir, save_json

STEP_FILES = {
    "audit": "01_audit_report.json",
    "cleaning": "02_cleaning_report.json",
    "annotations": "03_annotations_report.json",
    "preprocessing": "04_preprocessing_report.json",
    "splits": "05_splits_report.json",
    "compatibility": "06_compatibility_report.json",
    "controls": "07_controls_report.json",
}


class PipelineError(RuntimeError):
    pass


def save_report(cfg: dict, name: str, report: dict) -> None:
    save_json(report, processed_dir(cfg) / STEP_FILES[name])


def required_modalities(modality: str) -> list[str]:
    return {"ir": ["ir"], "rgb": ["rgb"], "rgb_ir": ["rgb", "ir"]}[modality]


def motion_source_modality(modality: str) -> str:
    return "ir" if "ir" in required_modalities(modality) else "rgb"
