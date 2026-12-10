import numpy as np

from nannycare.data.masks import apply_spatial_mask, load_mask, make_frame_fn, mask_status

MASK = np.zeros((20, 30), dtype=bool)
MASK[5:15, 10:20] = True


def test_multiply_zeroes_outside_roi():
    f = np.full((20, 30, 3), 200, dtype=np.uint8)
    out, mode = apply_spatial_mask(f, MASK, "multiply")
    assert mode == "multiply" and out.shape == f.shape
    assert (out[MASK] == 200).all() and (out[~MASK] == 0).all()


def test_crop_bbox_with_margin():
    f = np.arange(20 * 30, dtype=np.uint8).reshape(20, 30)
    out, mode = apply_spatial_mask(f, MASK, "crop_bbox", margin=0)
    assert mode == "crop_bbox" and out.shape == (10, 10)
    out2, _ = apply_spatial_mask(f, MASK, "crop_bbox", margin=2)
    assert out2.shape == (14, 14)


def test_fallback_full_frame_when_missing_or_empty():
    f = np.ones((20, 30), dtype=np.uint8)
    for m in (None, np.zeros((20, 30), dtype=bool)):
        out, mode = apply_spatial_mask(f, m, "multiply")
        assert mode == "full_frame_fallback" and np.array_equal(out, f)


def test_mask_resized_to_frame_size():
    f = np.full((40, 60), 9, dtype=np.uint8)
    out, _ = apply_spatial_mask(f, MASK, "multiply")
    assert out.shape == (40, 60) and out.max() == 9 and out.min() == 0


def test_frame_fn_output_resolution_and_channels():
    fn = make_frame_fn(MASK, "crop_bbox", (32, 32), 1)
    assert fn(np.zeros((20, 30), dtype=np.uint8)).shape == (32, 32, 1)
    assert fn(np.zeros((20, 30, 3), dtype=np.uint8)).shape == (32, 32, 3)


def test_mask_status_and_loading(tmp_path):
    assert mask_status(None) == "missing_fallback"
    assert mask_status(np.zeros((4, 4), dtype=bool)) == "empty_fallback"
    assert mask_status(MASK) == "ok"
    np.save(tmp_path / "m.npy", MASK.astype(np.uint8))
    assert load_mask(tmp_path / "m.npy").dtype == bool
    assert load_mask(tmp_path / "absent.npy") is None


def test_pipeline_reports_two_mask_fallbacks(pipeline_env):
    _, _, reports = pipeline_env
    assert len(reports["controls"]["mask_fallback_recordings"]) == 2
    assert reports["controls"]["checks"]["mask_integrity"]["passed"]
