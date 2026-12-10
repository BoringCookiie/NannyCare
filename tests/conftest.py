import pytest

from nannycare.config import deep_update, load_config, load_contract
from nannycare.data.dummy_generator import generate_dummy_dataset


def make_cfg(tmp_path, **over):
    cfg = load_config("configs/default_dummy.yaml")
    cfg = deep_update(cfg, {"paths": {"raw_dir": str(tmp_path / "raw"), "processed_dir": str(tmp_path / "proc"),
                                      "artifacts_dir": str(tmp_path / "art"), "reports_dir": str(tmp_path / "rep")}})
    return deep_update(cfg, over) if over else cfg


def small_contract(cfg, res=64):
    c = load_contract(cfg)
    c["input"]["resolution"] = [res, res]
    return c


@pytest.fixture(scope="session")
def pipeline_env(tmp_path_factory):
    """Jeu factice 18 sujets + pipeline complet (resolution reduite pour la vitesse)."""
    from nannycare.pipeline.runner import run_full_pipeline
    tmp = tmp_path_factory.mktemp("e2e")
    cfg = make_cfg(tmp, training={"epochs": 1, "batch_size": 8, "device": "cpu"},
                   evaluation={"latency": {"warmup": 1, "runs": 3}})
    contract = small_contract(cfg)
    generate_dummy_dataset(cfg)
    reports = run_full_pipeline(cfg, contract, verbose=False)
    return cfg, contract, reports
