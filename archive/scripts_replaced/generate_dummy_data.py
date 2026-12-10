"""Genere le jeu de donnees factice (18 sujets)."""
import argparse

import _bootstrap  # noqa: F401
from nannycare.config import load_config, set_seed
from nannycare.data.dummy_generator import generate_dummy_dataset

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default_dummy.yaml")
    cfg = load_config(ap.parse_args().config)
    set_seed(cfg["seed"])
    print(generate_dummy_dataset(cfg))
