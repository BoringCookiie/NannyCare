import h5py
import numpy as np

from nannycare.config import load_config, deep_update
from nannycare.data.hdf5_io import read_resp_hdf5
from nannycare.data.index import discover_recordings
from nannycare.data.video_io import probe_video_metadata, write_mp4_video
from nannycare.pipeline.step3_annotations import load_motion_labels, target_grid

KEYS = {"signal_key": "respiration", "timestamps_key": None, "sampling_rate_attr": None, "default_fs_hz": None}


def _touch(p):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"x")


def _cfg(tmp_path, alias=None, cap=None):
    cfg = load_config("configs/air400_real_sample.yaml")
    src = [{"prefix": "AIR400", "path": str(tmp_path / "AIR_400"), "hdf5_subdir": "out", "hdf5_fs_hz": 10.0},
           {"prefix": "AIR125", "path": str(tmp_path / "AIR_125"), "hdf5_subdir": "", "hdf5_fs_hz": None}]
    return deep_update(cfg, {"dataset": {"layout": {"sources": src, "subject_alias_map": alias or {},
                                                    "max_recordings_per_subject": cap}}})


def _tree(tmp_path):
    for n in ("1", "2", "10"):
        _touch(tmp_path / "AIR_400" / "S01" / f"{n}.mp4")
    _touch(tmp_path / "AIR_400" / "S01" / "out" / "1.hdf5")
    _touch(tmp_path / "AIR_400" / "S01" / "out" / "10.hdf5")
    _touch(tmp_path / "AIR_400" / "S01" / "vis_output" / "1.mp4")
    _touch(tmp_path / "AIR_400" / "S01" / "original_videos" / "9.mp4")
    _touch(tmp_path / "AIR_400" / "S01" / "._1.mp4")
    _touch(tmp_path / "AIR_400" / "__MACOSX" / "S99" / "1.mp4")
    _touch(tmp_path / "AIR_125" / "S06" / "001.hdf5")
    _touch(tmp_path / "AIR_125" / "S01" / "001.mp4")
    _touch(tmp_path / "AIR_125" / "S01" / "001.hdf5")


def test_discovery_filters_and_pairs(tmp_path):
    _tree(tmp_path)
    recs = {r["recording_id"]: r for r in discover_recordings(_cfg(tmp_path))}
    assert set(recs) == {"AIR400_S01_1", "AIR400_S01_10", "AIR400_S01_2", "AIR125_S06_001", "AIR125_S01_001"}
    assert recs["AIR400_S01_1"]["hdf5"] and recs["AIR400_S01_1"]["video"] == recs["AIR400_S01_1"]["ir"]
    assert recs["AIR400_S01_2"]["hdf5"] is None        # MP4 sans HDF5 : conserve pour l'audit
    assert recs["AIR125_S06_001"]["video"] is None     # HDF5 sans MP4
    assert recs["AIR400_S01_1"]["hdf5_fs_hz"] == 10.0 and recs["AIR125_S01_001"]["hdf5_fs_hz"] is None


def test_discovery_alias_and_cap(tmp_path):
    _tree(tmp_path)
    recs = discover_recordings(_cfg(tmp_path, alias={"AIR400_S01": "BABY_X", "AIR125_S01": "BABY_X"}, cap=1))
    by = {r["recording_id"]: r["subject_id"] for r in recs}
    assert by["AIR400_S01_1"] == "BABY_X" and by["AIR125_S01_001"] == "BABY_X"
    assert sum(r["recording_id"].startswith("AIR400_S01") for r in recs) == 1


def test_hdf5_fs_from_duration_and_default(tmp_path):
    with h5py.File(tmp_path / "a.hdf5", "w") as f:
        f.create_dataset("respiration", data=np.random.rand(900))
        f.create_dataset("filename", data=b"x.mp4")
    r = read_resp_hdf5(tmp_path / "a.hdf5", KEYS, fallback_duration_sec=60.0)
    assert abs(r["fs_hz"] - 15.0) < 1e-9 and len(r["timestamps"]) == 900
    assert read_resp_hdf5(tmp_path / "a.hdf5", KEYS, default_fs_hz=10.0)["fs_hz"] == 10.0
    try:
        read_resp_hdf5(tmp_path / "a.hdf5", KEYS)
        assert False
    except ValueError:
        pass


def test_visual_modality_detection(tmp_path):
    gray = np.full((8, 32, 32, 3), 100, dtype=np.uint8)
    color = gray.copy()
    color[..., 0] = 220
    write_mp4_video(tmp_path / "g.mp4", gray, 10.0)
    write_mp4_video(tmp_path / "c.mp4", color, 10.0)
    assert probe_video_metadata(tmp_path / "g.mp4")["visual_modality"] == "IR"
    assert probe_video_metadata(tmp_path / "c.mp4")["visual_modality"] == "RGB"


def test_no_annotations_means_unavailable_labels():
    labels, avail = load_motion_labels(None, np.arange(10) / 4.0, {"segments_key": "s", "start_key": "a", "end_key": "b"})
    assert not avail and labels.sum() == 0


def test_max_duration_caps_grid():
    assert len(target_grid(60.9, 60.0, 4.0)) == 240
    assert len(target_grid(60.9, 60.0, 4.0, max_duration=20.0)) == 80
