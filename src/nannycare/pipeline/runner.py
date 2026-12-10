"""Enchaine les 8 etapes de preparation."""
from __future__ import annotations

from .common import PipelineError
from .step1_audit import run_audit
from .step2_cleaning import run_cleaning
from .step3_annotations import run_annotations
from .step4_preprocessing import run_preprocessing
from .step5_splits import run_splits
from .step6_compatibility import run_compatibility
from .step7_controls import run_controls
from .step8_documentation import run_documentation

STEPS = [("audit", run_audit), ("cleaning", run_cleaning), ("annotations", run_annotations),
         ("preprocessing", run_preprocessing), ("splits", run_splits),
         ("compatibility", run_compatibility), ("controls", run_controls)]


def run_full_pipeline(cfg: dict, contract: dict, verbose: bool = True, stop_after: str | None = None) -> dict:
    reports: dict = {}
    for i, (name, fn) in enumerate(STEPS, 1):
        if verbose:
            print(f"[pipeline] etape {i}/8 : {name}")
        reports[name] = fn(cfg, contract, reports)
        if stop_after == name:
            if verbose:
                print(f"[pipeline] arret apres l'etape '{name}' (--stop-after)")
            return reports
    if not reports["controls"]["all_passed"]:
        bad = {k: v["errors"] for k, v in reports["controls"]["checks"].items() if not v["passed"]}
        raise PipelineError(f"controles qualite en echec : {bad}")
    if verbose:
        print("[pipeline] etape 8/8 : documentation")
    reports["documentation"] = run_documentation(cfg, contract, reports)
    return reports
