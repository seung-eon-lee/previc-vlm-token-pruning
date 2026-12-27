# SPDX-License-Identifier: Apache-2.0
"""examples/visualize.py: every token must be drawn at the image area it came from."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from previc import Selection

_PATH = Path(__file__).resolve().parents[1] / "examples" / "visualize.py"
_spec = importlib.util.spec_from_file_location("previc_visualize", _PATH)
viz = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(viz)


def _selection(indices, units, per_unit, anchors=(0, 1)):
    kept = np.bincount(np.asarray(indices) // per_unit, minlength=units)
    return Selection(indices=np.asarray(indices), kept_per_frame=tuple(int(k) for k in kept),
                     target_tokens=len(indices), realized_tokens=len(indices), input_tokens=units * per_unit,
                     n_frames=units, tokens_per_frame=per_unit, anchor_frames=anchors)


def _qwen(t, h, w):
    vision = SimpleNamespace(spatial_merge_size=2, temporal_patch_size=2)
    model = SimpleNamespace(config=SimpleNamespace(model_type="qwen2_5_vl", vision_config=vision))
    return model, {"video_grid_thw": np.array([[t, h, w]])}


def test_token_is_drawn_at_its_own_area():
    # 2 units of 3 rows x 5 columns; keep unit 1, row 2, column 1 -> flat index 15 + 2*5 + 1
    sel = _selection([26], units=2, per_unit=15)
    model, inputs = _qwen(2, 6, 10)
    rows, cols, per_unit = viz.token_grid(model, inputs, sel)
    assert (rows, cols, per_unit) == (3, 5, 2)
    masks = viz.kept_masks(sel, rows, cols)
    assert np.argwhere(masks).tolist() == [[1, 2, 1]]

    frame = np.full((30, 50, 3), 200, dtype=np.uint8)
    drawn = viz.dim_dropped(frame, masks[1], background=(0, 0, 0))
    bright = (drawn == 200).all(-1)
    expected = np.zeros((30, 50), dtype=bool)
    expected[20:30, 10:20] = True
    assert np.array_equal(bright, expected)


def test_grid_must_match_the_selection():
    model, inputs = _qwen(2, 6, 8)
    with pytest.raises(RuntimeError, match="does not match"):
        viz.token_grid(model, inputs, _selection([0], units=2, per_unit=15))


def test_unmapped_family_is_refused():
    model = SimpleNamespace(config=SimpleNamespace(model_type="llava_next_video"))
    with pytest.raises(NotImplementedError):
        viz.token_grid(model, {}, _selection([0], units=2, per_unit=16))


@pytest.mark.parametrize("anchors", [(0, 1), (0, 4), (0, 15)])
def test_shown_units_include_the_anchors(anchors):
    units = viz._shown_units(_selection([0], units=16, per_unit=4, anchors=anchors), 4)
    assert len(units) == 4 and units == sorted(units) and set(anchors) <= set(units)


@pytest.mark.parametrize("family", ["qwen2_5_vl", "qwen3_vl", "llava_onevision"])
def test_selection_from_a_model(family):
    pytest.importorskip("transformers")
    import torch

    import test_hf

    build = {"qwen2_5_vl": test_hf._qwen25, "qwen3_vl": test_hf._qwen3, "llava_onevision": test_hf._llava_ov}
    torch.manual_seed(0)
    model = build[family]().eval()
    inputs = test_hf.make_inputs(family)
    sels = viz.select_tokens(model, inputs, [0.5, 0.25])
    grid = viz.token_grid(model, inputs, sels[0.5])
    for sel in sels.values():
        masks = viz.kept_masks(sel, *grid[:2])
        assert masks.shape == (4, 4, 4) and masks.sum() == sel.realized_tokens
        assert tuple(masks.sum((1, 2))) == tuple(sel.kept_per_frame)


def test_figure_and_animation(tmp_path):
    image = pytest.importorskip("PIL.Image")
    frames = np.random.default_rng(0).integers(0, 256, (8, 36, 60, 3), dtype=np.uint8)
    meta = {"fps": 10.0, "frames_indices": list(range(0, 80, 10))}
    sels = {0.5: _selection(list(range(0, 60, 2)), units=4, per_unit=15)}
    viz.save_figure(viz.draw_figure(frames, meta, sels, (3, 5, 2), width=600), tmp_path / "f.png")
    assert image.open(tmp_path / "f.png").width == 600
    for name in ("a.webp", "a.gif"):
        viz.save_animation(viz.draw_animation(frames, sels, (3, 5, 2), width=300), tmp_path / name)
        assert image.open(tmp_path / name).n_frames == 8
