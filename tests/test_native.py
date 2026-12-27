# SPDX-License-Identifier: Apache-2.0
"""C core through ctypes, with numpy only (no torch): the test every release wheel must pass."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import previc
from previc import PreViCConfig, _native

GOLDEN = Path(__file__).parent / "data" / "golden_native.npz"


def test_library_is_the_packaged_one():
    lib = _native.load_library()  # raises if the wheel has no usable libprevic
    assert Path(lib._name).resolve().parent == Path(previc.__file__).resolve().parent
    assert lib.previc_version_string().decode() == previc.__version__


def test_numpy_only():
    """`import previc` and a numpy selection work without importing torch."""

    code = (
        "import sys; sys.modules['torch'] = None\n"  # any `import torch` now raises ImportError
        "import numpy as np, previc\n"
        "x = np.random.default_rng(0).standard_normal((4, 20, 8), dtype=np.float32)\n"
        "s = previc.select(x, 0.3)\n"
        "assert isinstance(s.indices, np.ndarray) and s.realized_tokens == len(s.indices) > 0\n"
        "assert previc.prune(x, 0.3).shape == (s.realized_tokens, 8)\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize("mode", ["paper", "exact"])
@pytest.mark.parametrize("ratio", [0.1, 0.3, 0.5])
def test_golden(ratio, mode):
    """Indices stored from the PyTorch backend for inputs stored in the same file."""

    data = np.load(GOLDEN)
    names = sorted(k for k in data.files if k.startswith("x"))
    assert names
    for name in names:
        sel = previc.select(data[name], ratio, PreViCConfig(budget_mode=mode), backend="native")
        want = data[f"idx_{name}_{int(ratio * 100)}_{mode}"]
        np.testing.assert_array_equal(sel.indices, want, err_msg=name)
