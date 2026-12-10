"""Entrainement + evaluation (test) + latence + export embarque, a partir du pipeline deja execute."""
import argparse

import _bootstrap  # noqa: F401
import torch
from nannycare.config import load_config, load_contract, set_seed
from nannycare.data.dataset import WindowedAIR400Dataset
from nannycare.evaluation.metrics import benchmark_latency, evaluate_model, write_evaluation_report
from nannycare.export.embedded import export_all
from nannycare.training.trainer import get_device, make_loader, motion_labels_available, train_model


def train_and_evaluate(cfg, contract):
    res = train_model(cfg, contract)
    model, device = res["model"], get_device(cfg["training"]["device"])
    test_ds = WindowedAIR400Dataset(cfg, contract, "test")
    metrics = evaluate_model(model, make_loader(test_ds, cfg, False, cfg["seed"]), device, contract,
                             cfg["evaluation"]["motion_threshold"], motion_labels_available(cfg))
    sample = test_ds[0][0].unsqueeze(0)
    lat = cfg["evaluation"]["latency"]
    latency = benchmark_latency(model.cpu().eval(), sample, contract, lat["warmup"], lat["runs"])
    export = export_all(cfg, contract, model, sample)
    write_evaluation_report(cfg, metrics, latency, export)
    return metrics, latency, export


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default_dummy.yaml")
    cfg = load_config(ap.parse_args().config)
    set_seed(cfg["seed"])
    m, l, e = train_and_evaluate(cfg, load_contract(cfg))
    print(m)
    print(l)
