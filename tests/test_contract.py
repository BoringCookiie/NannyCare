from torch.utils.data import DataLoader

from nannycare.config import load_contract, load_config
from nannycare.contract import check_contract_consistency, spec_from_contract, validate_input_batch
from nannycare.data.dataset import WindowedAIR400Dataset


def test_contract_file_is_consistent():
    c = load_contract(load_config("configs/default_dummy.yaml"))
    assert check_contract_consistency(c) == []
    s = spec_from_contract(c)
    assert (s.window_frames, s.stride_frames, s.resolution) == (16, 4, (224, 224))
    assert c["tbd_air400_parameters"] and all(v is None for v in c["tbd_air400_parameters"].values())


def test_dataset_batch_matches_contract(pipeline_env):
    cfg, contract, _ = pipeline_env
    ds = WindowedAIR400Dataset(cfg, contract, "train")
    x, tgt, meta = next(iter(DataLoader(ds, batch_size=4)))
    assert validate_input_batch(x, tgt, contract) == []
    assert x.shape == (4, 16, 1, 64, 64)


def test_input_validator_detects_violation(pipeline_env):
    cfg, contract, _ = pipeline_env
    ds = WindowedAIR400Dataset(cfg, contract, "val")
    x, tgt, _ = next(iter(DataLoader(ds, batch_size=2)))
    assert validate_input_batch(x[:, :8], tgt, contract)
