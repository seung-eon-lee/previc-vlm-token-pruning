# SPDX-License-Identifier: Apache-2.0
"""Frame reading in examples/quickstart.py (also used by the notebook and the other examples)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

av = pytest.importorskip("av")
pytest.importorskip("transformers")

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("quickstart", ROOT / "examples" / "quickstart.py")
quickstart = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(quickstart)


@pytest.mark.parametrize("n_frames", [1, 7, 16, 400])  # 400: more than the clip has
def test_read_frames_equals_decoding_everything(n_frames):
    path = ROOT / "assets" / "wild_horses.webm"
    with av.open(str(path)) as container:
        everything = [f.to_ndarray(format="rgb24") for f in container.decode(video=0)]
    frames, meta = quickstart.read_frames(path, n_frames)
    idx = np.linspace(0, len(everything) - 1, n_frames).round().astype(int)
    assert meta["total_num_frames"] == len(everything)
    assert meta["frames_indices"] == idx.tolist()
    assert np.array_equal(frames, np.stack([everything[i] for i in idx]))


def test_rotation_is_counter_clockwise():
    image = np.zeros((2, 3, 3), np.uint8)
    image[0, 2] = 255  # top right
    assert quickstart._upright(image, 90)[0, 0].all()  # top left after a counter-clockwise turn
    assert quickstart._upright(image, -90).shape == (3, 2, 3)
    assert quickstart._upright(image, -90)[2, 1].all()  # bottom right after a clockwise turn
    assert np.array_equal(quickstart._upright(image, 180), image[::-1, ::-1])
    assert np.array_equal(quickstart._upright(image, 0), image)
