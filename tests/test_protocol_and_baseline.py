import numpy as np
import pandas as pd

from nannycare.evaluation.logo import make_logo_folds, summarize_logo_metrics
from nannycare.evaluation.metrics import activity_metrics
from nannycare.models.baseline_motion_resp import extract_thoracic_motion_signal, predict_recording_windows_baseline


def test_activity_metrics_refuses_score_without_negative_class():
    res = activity_metrics([1, 1, 1, 1], [1, 1, 1, 1])
    assert res["status"] == "N/A" and res["n_negative"] == 0
    res2 = activity_metrics([1, 1, 0, 0], [1, 1, 1, 1])
    assert abs(res2["balanced_accuracy"] - 0.5) < 1e-9
    assert res2["f1_pause"] == 0.0 and res2["specificity_pause"] == 0.0
    res3 = activity_metrics([1, 1, 0, 0], [1, 1, 0, 0])
    assert res3["balanced_accuracy"] == 1.0 and res3["f1_pause"] == 1.0


def test_logo_folds_excludes_ambiguous_and_keeps_internal_val():
    df = pd.DataFrame({"subject_id": ["A", "B", "C", "D"] * 5})
    folds = make_logo_folds(df, ambiguous_groups={"D"}, include_ambiguous=False)
    assert len(folds) == 3
    for f in folds:
        assert f["test_group"] != "D"
        assert f["test_group"] not in f["train_groups"]
        assert f["internal_val_group"] != f["test_group"]
        assert f["internal_val_group"] not in f["train_groups"]
    s = summarize_logo_metrics([{"mae_bpm": 2.0, "rmse_bpm": 3.0, "pearson": 0.5},
                                {"mae_bpm": 4.0, "rmse_bpm": 5.0, "pearson": 0.7}])
    assert abs(s["mae_bpm"]["mean"] - 3.0) < 1e-9 and s["mae_bpm"]["std"] > 0


def test_non_learned_baseline_recovers_synthetic_breathing_video():
    fps = 4.0
    n = 120  # 30 s
    t = np.arange(n) / fps
    bpm = 24.0  # 0.4 Hz
    frames = np.full((n, 64, 64, 1), 120.0, dtype=np.float32)
    # Oscillation thoracique au centre
    osc = 20.0 * np.sin(2 * np.pi * (bpm / 60.0) * t)[:, None, None, None]
    frames[:, 16:48, 16:48, :] += osc
    sig = extract_thoracic_motion_signal(frames.astype(np.uint8))
    assert sig.shape == (n,)
    preds = predict_recording_windows_baseline(frames.astype(np.uint8), fps, np.array([24, 48]), np.array([40, 64]),
                                               bpm_range=(10.0, 90.0), method="fft_12s")
    assert np.all(np.abs(preds - bpm) < 2.0)
