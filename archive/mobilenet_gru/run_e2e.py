"""Bout en bout sur donnees factices : generation -> 8 etapes -> entrainement -> metriques -> export."""
import argparse
import time

import _bootstrap  # noqa: F401
from nannycare.config import load_config, load_contract, set_seed
from nannycare.data.dummy_generator import generate_dummy_dataset
from nannycare.pipeline.runner import run_full_pipeline
from train_and_evaluate import train_and_evaluate

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default_dummy.yaml")
    ap.add_argument("--skip-generate", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config)
    contract = load_contract(cfg)
    set_seed(cfg["seed"])
    t0 = time.time()
    if not a.skip_generate:
        print("[e2e] generation :", generate_dummy_dataset(cfg))
    run_full_pipeline(cfg, contract)
    metrics, latency, export = train_and_evaluate(cfg, contract)
    print("[e2e] mouvement :", {k: metrics["abnormal_motion"].get(k) for k in ("precision", "recall", "status")})
    print("[e2e] frequence resp :", metrics["resp_rate"])
    print("[e2e] latence :", {k: round(latency[k], 1) for k in ("mean_ms", "p95_ms")})
    print(f"[e2e] termine en {time.time() - t0:.0f}s")
