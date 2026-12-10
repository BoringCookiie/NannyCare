import json

import pytest

from nannycare.config import artifacts_dir, reports_dir
from nannycare.contract import spec_from_contract
from nannycare.data.dataset import WindowedAIR400Dataset
from nannycare.evaluation.metrics import benchmark_latency, binary_prf, evaluate_model, rate_error_metrics
from nannycare.training.trainer import get_device, make_loader, train_model


def test_pipeline_steps_all_passed(pipeline_env):
    cfg, _, reports = pipeline_env
    assert reports["controls"]["all_passed"]
    assert reports["audit"]["n_subjects"] == 18 and reports["audit"]["n_recordings"] == 36
    assert reports["cleaning"]["n_rejected"] == 0 and reports["cleaning"]["n_signals_interpolated"] == 2
    assert (reports_dir(cfg) / "pipeline_report.md").exists()


def test_metric_functions():
    m = binary_prf([1, 1, 0, 0], [1, 0, 0, 1])
    assert m["precision"] == 0.5 and m["recall"] == 0.5
    assert binary_prf([0, 0], [0, 0])["recall"] == 0.0
    r = rate_error_metrics([40, 50, 99], [42, 49, 0], [1, 1, 0])
    assert r["n_valid"] == 2 and abs(r["mae_bpm"] - 1.5) < 1e-9
    assert rate_error_metrics([1], [1], [0])["mae_bpm"] is None


def test_train_evaluate_latency(pipeline_env):
    cfg, contract, _ = pipeline_env
    res = train_model(cfg, contract)
    assert len(res["history"]) == 1 and (artifacts_dir(cfg) / "checkpoints" / "mobilenet_v3_gru_best.pt").exists()
    ds = WindowedAIR400Dataset(cfg, contract, "test")
    metrics = evaluate_model(res["model"], make_loader(ds, cfg, False, 0), get_device("cpu"), contract)
    assert metrics["n_windows"] == len(ds)
    assert set(metrics) >= {"abnormal_motion", "resp_activity", "resp_rate", "motion_dynamics_mae"}
    lat = benchmark_latency(res["model"].cpu(), ds[0][0].unsqueeze(0), contract, 1, 3)
    assert lat["mean_ms"] > 0 and "meets_alert_budget" in lat
    json.dumps(metrics)
