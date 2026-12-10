"""Execute les 8 etapes de preparation (sur donnees factices ou reelles selon la config)."""
import argparse

import _bootstrap  # noqa: F401
from nannycare.config import load_config, load_contract, set_seed
from nannycare.pipeline.runner import run_full_pipeline

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default_dummy.yaml")
    ap.add_argument("--stop-after", default=None,
                    choices=["audit", "cleaning", "annotations", "preprocessing", "splits", "compatibility", "controls"])
    a = ap.parse_args()
    cfg = load_config(a.config)
    set_seed(cfg["seed"])
    run_full_pipeline(cfg, load_contract(cfg), stop_after=a.stop_after)
