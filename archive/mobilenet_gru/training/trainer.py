"""Boucle d'entrainement multi-taches."""
from __future__ import annotations

import time

import torch
from torch.utils.data import DataLoader

from ..config import artifacts_dir, load_json, processed_dir, save_json, set_seed
from ..contract import spec_from_contract
from ..data.dataset import WindowedAIR400Dataset
from ..models.mobilenet_gru import MobileNetV3GRU, MultiTaskLoss


def motion_labels_available(cfg: dict) -> bool:
    p = processed_dir(cfg) / "03_annotations_report.json"
    if not p.exists():
        return True
    return load_json(p).get("n_with_labels", 0) > 0


def get_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def model_kwargs(cfg: dict, contract: dict) -> dict:
    spec = spec_from_contract(contract)
    m = cfg["model"]
    return dict(in_channels=spec.channels, hidden_size=m["hidden_size"], num_layers=m["num_layers"],
                dropout=m["dropout"], bidirectional=m["bidirectional"], pretrained=m["pretrained"],
                num_motion_classes=spec.num_classes, resp_rate_range=spec.rate_range,
                freeze_backbone=m["freeze_backbone"])


def build_model(cfg: dict, contract: dict) -> MobileNetV3GRU:
    return MobileNetV3GRU(**model_kwargs(cfg, contract))


def make_loader(ds, cfg, shuffle, seed):
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(ds, batch_size=cfg["training"]["batch_size"], shuffle=shuffle,
                      num_workers=cfg["training"]["num_workers"], generator=g)


def to_device(targets: dict, device):
    return {k: v.to(device) for k, v in targets.items()}


def train_model(cfg: dict, contract: dict) -> dict:
    seed = int(cfg["seed"])
    set_seed(seed)
    tcfg = cfg["training"]
    device = get_device(tcfg["device"])
    ds = {s: WindowedAIR400Dataset(cfg, contract, s) for s in ("train", "val")}
    if len(ds["train"]) == 0:
        raise ValueError("partition train vide")
    model = build_model(cfg, contract).to(device)
    mean, std = ds["train"].dynamics_stats()
    model.set_dynamics_stats(mean, std)
    weights = dict(tcfg["loss_weights"])
    if not motion_labels_available(cfg):
        weights["motion"] = 0.0  # aucune etiquette de mouvement anormal (TBD) : tache desactivee
        print("[train] etiquettes de mouvement absentes -> poids de la tache 'motion' = 0")
    crit = MultiTaskLoss(weights)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])
    train_loader = make_loader(ds["train"], cfg, True, seed)
    val_loader = make_loader(ds["val"], cfg, False, seed)
    ckpt_dir = artifacts_dir(cfg) / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "mobilenet_v3_gru_best.pt"
    history, best = [], float("inf")
    for epoch in range(1, int(tcfg["epochs"]) + 1):
        t0 = time.time()
        model.train()
        tot, n = 0.0, 0
        for x, tgt, _ in train_loader:
            x, tgt = x.to(device), to_device(tgt, device)
            loss, _ = crit(model(x), tgt, model.dyn_std)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, tcfg["grad_clip"])
            opt.step()
            tot += loss.item() * x.shape[0]
            n += x.shape[0]
        model.eval()
        vt, vn = 0.0, 0
        with torch.no_grad():
            for x, tgt, _ in val_loader:
                x, tgt = x.to(device), to_device(tgt, device)
                loss, _ = crit(model(x), tgt, model.dyn_std)
                vt += loss.item() * x.shape[0]
                vn += x.shape[0]
        rec = {"epoch": epoch, "train_loss": tot / max(n, 1), "val_loss": vt / max(vn, 1),
               "seconds": time.time() - t0}
        history.append(rec)
        print(f"[train] epoch {epoch}: train={rec['train_loss']:.4f} val={rec['val_loss']:.4f} ({rec['seconds']:.1f}s)")
        if rec["val_loss"] < best:
            best = rec["val_loss"]
            torch.save({"state_dict": model.state_dict(), "model_kwargs": model_kwargs(cfg, contract),
                        "epoch": epoch, "contract_version": contract["contract_version"]}, ckpt_path)
    metrics_dir = artifacts_dir(cfg) / "metrics"
    save_json({"history": history, "best_val_loss": best, "seed": seed,
               "n_train_windows": len(ds["train"]), "n_val_windows": len(ds["val"])},
              metrics_dir / "train_history.json")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return {"model": model, "history": history, "checkpoint": str(ckpt_path), "device": str(device)}
