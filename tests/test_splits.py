import numpy as np
import pandas as pd
import pytest

from nannycare.data.windowing import split_subjects
from nannycare.pipeline.step7_controls import check_no_leakage

SUBJECTS = [f"SUBJ_{i:02d}" for i in range(1, 19)]
CFG = {"train": 12, "val": 3, "test": 3, "ratios": None}


def test_split_disjoint_and_complete():
    m = split_subjects(SUBJECTS, CFG, seed=42)
    sets = {k: {s for s, v in m.items() if v == k} for k in ("train", "val", "test")}
    assert len(m) == 18
    assert [len(sets[k]) for k in ("train", "val", "test")] == [12, 3, 3]
    assert not (sets["train"] & sets["val"] or sets["train"] & sets["test"] or sets["val"] & sets["test"])


def test_split_reproducible_and_seed_sensitive():
    assert split_subjects(SUBJECTS, CFG, 42) == split_subjects(SUBJECTS, CFG, 42)
    assert split_subjects(SUBJECTS, CFG, 42) != split_subjects(SUBJECTS, CFG, 7)


def test_split_ratios():
    m = split_subjects(SUBJECTS, {"train": None, "val": None, "test": None, "ratios": {"val": 0.17, "test": 0.16}}, 1)
    assert sorted(np.bincount([["train", "val", "test"].index(v) for v in m.values()])) == [3, 3, 12]


def test_split_too_few_subjects():
    with pytest.raises(ValueError):
        split_subjects(["a", "b"], CFG, 0)


def test_leakage_detector_catches_leak():
    df = pd.DataFrame({"subject_id": ["a", "a", "b"], "split": ["train", "val", "test"]})
    errs = check_no_leakage(df, {"train": ["a"], "val": ["a"], "test": ["b"]})
    assert errs


def test_unvalidated_subject_mapping_blocks_split(pipeline_env):
    from nannycare.config import deep_update
    from nannycare.pipeline.common import PipelineError
    from nannycare.pipeline.step5_splits import run_splits
    cfg, contract, _ = pipeline_env
    locked = deep_update(cfg, {"dataset": {"layout": {"require_validated_subject_mapping": True,
                                                      "subject_mapping_validated": False}}})
    with pytest.raises(PipelineError):
        run_splits(locked, contract, {})
    ok = deep_update(locked, {"dataset": {"layout": {"subject_mapping_validated": True}}})
    assert run_splits(ok, contract, {})["split_unit"] == "subject_id"


def test_no_window_leak_in_real_pipeline(pipeline_env):
    cfg, _, reports = pipeline_env
    from nannycare.config import processed_dir
    df = pd.read_csv(processed_dir(cfg) / "windows_with_splits.csv")
    assert (df.groupby("subject_id")["split"].nunique() == 1).all()
    assert df["subject_id"].nunique() == 18
    assert reports["controls"]["checks"]["no_subject_leakage"]["passed"]
