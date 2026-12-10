"""Chargement de la configuration YAML/JSON, resolution des chemins, seeds."""
from __future__ import annotations

import copy
import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _load_file(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        if path.suffix.lower() == ".json":
            return json.load(f)
        return yaml.safe_load(f)


def load_config(path: str | Path | None = None) -> dict:
    path = Path(path) if path else PROJECT_ROOT / "configs" / "default_dummy.yaml"
    if not path.is_absolute() and not path.exists():
        path = PROJECT_ROOT / path
    cfg = _load_file(path)
    cfg["_root"] = str(PROJECT_ROOT)
    cfg["_config_path"] = str(path)
    return cfg


def resolve_path(cfg: dict, rel: str | Path) -> Path:
    p = Path(rel)
    return p if p.is_absolute() else Path(cfg.get("_root", PROJECT_ROOT)) / p


def load_contract(cfg_or_path: dict | str | Path | None = None) -> dict:
    if isinstance(cfg_or_path, dict):
        path = resolve_path(cfg_or_path, cfg_or_path["paths"]["contract"])
    elif cfg_or_path is None:
        path = PROJECT_ROOT / "configs" / "interface_contract_v0.yaml"
    else:
        path = Path(cfg_or_path)
    return _load_file(path)


def deep_update(base: dict, upd: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def set_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:  # pragma: no cover
        pass


def processed_dir(cfg: dict) -> Path:
    p = resolve_path(cfg, cfg["paths"]["processed_dir"])
    p.mkdir(parents=True, exist_ok=True)
    return p


def artifacts_dir(cfg: dict) -> Path:
    p = resolve_path(cfg, cfg["paths"]["artifacts_dir"])
    p.mkdir(parents=True, exist_ok=True)
    return p


def reports_dir(cfg: dict) -> Path:
    p = resolve_path(cfg, cfg["paths"]["reports_dir"])
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_json(obj: Any, path: str | Path) -> None:
    def default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return None if np.isnan(o) else float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        raise TypeError(f"Non serialisable: {type(o)}")

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=default)


def load_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
