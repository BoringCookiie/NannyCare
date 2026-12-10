"""Export embarque : quantification dynamique INT8, TorchScript, ONNX (si disponible)."""
from __future__ import annotations

import copy
import os

import torch
import torch.nn as nn

from ..config import artifacts_dir
from ..evaluation.metrics import benchmark_latency
from ..models.mobilenet_gru import ExportableMobileNetV3GRU, OUTPUT_NAMES


def _size_mb(path) -> float:
    return os.path.getsize(path) / 1e6


def quantize_dynamic_int8(model: nn.Module):
    q = torch.ao.quantization.quantize_dynamic(copy.deepcopy(model).cpu().eval(), {nn.Linear, nn.GRU}, dtype=torch.qint8)
    return q


def export_torchscript(model: nn.Module, sample: torch.Tensor, out_path):
    wrapper = ExportableMobileNetV3GRU(copy.deepcopy(model).cpu().eval()).eval()
    sample = sample.cpu()
    with torch.no_grad():
        ts = torch.jit.trace(wrapper, sample, check_trace=False)
        ts.save(str(out_path))
        loaded = torch.jit.load(str(out_path))
        ref, got = wrapper(sample), loaded(sample)
    diff = max(float((a - b).abs().max()) for a, b in zip(ref, got))
    return {"path": str(out_path), "size_mb": _size_mb(out_path), "max_abs_diff": diff, "parity_ok": diff < 1e-4}


def export_onnx(model: nn.Module, sample: torch.Tensor, out_path):
    try:
        import onnx  # noqa: F401
    except ImportError:
        return {"exported": False, "reason": "package onnx non installe", "install_hint": "pip install onnx onnxruntime",
                "next_step": "ONNX -> TFLite (onnx2tf) ou ONNX Runtime sur la cible embarquee"}
    import time as _time
    import numpy as _np
    wrapper = ExportableMobileNetV3GRU(copy.deepcopy(model).cpu().eval()).eval()
    x_cpu = sample.cpu()
    torch.onnx.export(wrapper, x_cpu, str(out_path), opset_version=17, input_names=["video"],
                      output_names=list(OUTPUT_NAMES), dynamic_axes={"video": {0: "batch"}})
    res = {"exported": True, "path": str(out_path), "size_mb": _size_mb(out_path)}
    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
        inp = {"video": x_cpu.numpy()}
        with torch.no_grad():
            ref = [t.numpy() for t in wrapper(x_cpu)]
        got = sess.run(None, inp)
        diff = max(float(_np.max(_np.abs(a - b))) for a, b in zip(ref, got))
        for _ in range(3):
            sess.run(None, inp)
        times = []
        for _ in range(20):
            t0 = _time.perf_counter()
            sess.run(None, inp)
            times.append((_time.perf_counter() - t0) * 1000.0)
        t = _np.asarray(times)
        res.update(ort_parity_max_abs_diff=diff, ort_parity_ok=bool(diff < 1e-3),
                   ort_cpu_latency_ms={"mean_ms": float(t.mean()), "p50_ms": float(_np.percentile(t, 50)),
                                       "p95_ms": float(_np.percentile(t, 95))})
    except Exception as e:
        res["ort_check_error"] = f"{type(e).__name__}: {e}"
    return res


def export_tflite(onnx_path, out_dir):
    """Tente la conversion ONNX -> TFLite via onnx2tf si installe."""
    import shutil as _shutil
    import subprocess as _sp
    from pathlib import Path as _Path
    if not _Path(onnx_path).exists():
        return {"exported": False, "reason": "fichier ONNX absent"}
    exe = _shutil.which("onnx2tf")
    if exe is None:
        return {"exported": False, "reason": "onnx2tf non installe",
                "install_hint": "pip install onnx2tf tensorflow"}
    tf_dir = _Path(out_dir) / "tflite_saved_model"
    proc = _sp.run([exe, "-i", str(onnx_path), "-o", str(tf_dir)], capture_output=True, text=True)
    if proc.returncode != 0:
        return {"exported": False, "reason": f"onnx2tf code {proc.returncode}", "stderr": proc.stderr[-500:]}
    tflites = sorted(tf_dir.glob("*.tflite"))
    return {"exported": bool(tflites), "files": [{"path": str(f), "size_mb": _size_mb(f)} for f in tflites]}


def export_all(cfg: dict, contract: dict, model: nn.Module, sample: torch.Tensor) -> dict:
    out_dir = artifacts_dir(cfg) / "exported"
    out_dir.mkdir(parents=True, exist_ok=True)
    lat = cfg["evaluation"]["latency"]
    cpu_model = copy.deepcopy(model).cpu().eval()
    sample = sample[:1].cpu()
    fp32_path = out_dir / "mobilenet_v3_gru_fp32_state.pt"
    torch.save(cpu_model.state_dict(), fp32_path)
    res = {"fp32": {"path": str(fp32_path), "size_mb": _size_mb(fp32_path),
                    "latency": benchmark_latency(cpu_model, sample, contract, lat["warmup"], lat["runs"])}}
    try:
        q = quantize_dynamic_int8(cpu_model)
        q_path = out_dir / "mobilenet_v3_gru_int8_state.pt"
        torch.save(q.state_dict(), q_path)
        with torch.no_grad():
            diff = max(float((a - b).abs().max()) for a, b in
                       zip(ExportableMobileNetV3GRU(cpu_model)(sample), ExportableMobileNetV3GRU(q)(sample)))
        res["int8_dynamic"] = {"path": str(q_path), "size_mb": _size_mb(q_path), "max_abs_diff_vs_fp32": diff,
                               "latency": benchmark_latency(q, sample, contract, lat["warmup"], lat["runs"]),
                               "note": "quantifie Linear+GRU uniquement ; convolutions restent FP32"}
    except Exception as e:  # pragma: no cover
        res["int8_dynamic"] = {"error": f"{type(e).__name__}: {e}"}
    try:
        res["torchscript"] = export_torchscript(cpu_model, sample, out_dir / "mobilenet_v3_gru_ts.pt")
    except Exception as e:  # pragma: no cover
        res["torchscript"] = {"error": f"{type(e).__name__}: {e}"}
    res["onnx"] = export_onnx(cpu_model, sample, out_dir / "mobilenet_v3_gru.onnx")
    if res["onnx"].get("exported"):
        res["tflite"] = export_tflite(out_dir / "mobilenet_v3_gru.onnx", out_dir)
    return res
