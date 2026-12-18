# SPDX-License-Identifier: Apache-2.0
import numpy as np
import pytest
import torch

import previc
from previc import PreViCConfig, target_count
from previc import _native

SHAPES = [(8, 16, 32), (2, 49, 64), (4, 196, 24), (16, 3, 8), (1, 64, 16), (32, 196, 48)]
RATIOS = [0.01, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0]


def _feats(shape, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=g)


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("ratio", RATIOS)
@pytest.mark.parametrize("mode", ["paper", "exact"])
def test_invariants(shape, ratio, mode):
    cfg = PreViCConfig(budget_mode=mode)
    x = _feats(shape)
    sel = previc.select(x, ratio, cfg, backend="torch")
    f, t, _ = shape
    idx = sel.indices
    assert idx.dtype == torch.long
    assert torch.all(idx[1:] > idx[:-1])
    assert sel.realized_tokens == idx.numel() == sum(sel.kept_per_frame)
    assert sel.target_tokens == target_count(f, t, ratio, cfg)
    if mode == "exact":
        assert sel.realized_tokens == sel.target_tokens
    if sel.path == "previc":
        assert sel.anchor_frames[0] == 0
        assert min(sel.kept_per_frame) >= min(cfg.min_keep_per_frame, t)
    if f == 1 and sel.target_tokens < t:
        assert sel.path == "spatial_fallback"


def test_target_count_round_half_even():
    cfg = PreViCConfig(min_keep_per_frame=0)
    assert target_count(1, 5, 0.5, cfg) == 2
    assert target_count(1, 7, 0.5, cfg) == 4
    assert target_count(16, 196, 0.3, PreViCConfig()) == round(16 * 196 * 0.3)
    with pytest.raises(ValueError):
        target_count(2, 4, 0.0)


def test_prune_matches_indices_and_flat_input():
    x = _feats((6, 20, 12), 1)
    kept, sel = previc.prune(x, 0.4, return_selection=True, backend="torch")
    assert torch.equal(kept, x.reshape(-1, 12)[sel.indices])
    sel2 = previc.select(x.reshape(-1, 12), 0.4, tokens_per_frame=20, backend="torch")
    assert torch.equal(sel.indices, sel2.indices)


def test_redundant_frames_are_dropped():
    # frames 1.. are near-copies of frame 0 except one frame with new content:
    # PreViC should spend its residual budget on the novel frame.
    g = torch.Generator().manual_seed(3)
    base = torch.randn(1, 50, 32, generator=g)
    x = base.repeat(8, 1, 1) + 1e-3 * torch.randn(8, 50, 32, generator=g)
    x[5] = torch.randn(50, 32, generator=g)
    sel = previc.select(x, 0.3, backend="torch")
    assert 5 in sel.anchor_frames or sel.kept_per_frame[5] == max(sel.kept_per_frame)


def test_numpy_roundtrip_torch_backend():
    x = _feats((5, 30, 16), 2).numpy()
    sel = previc.select(x, 0.3, backend="torch")
    assert isinstance(sel.indices, np.ndarray)


needs_native = pytest.mark.skipif(not _native.available(), reason="libprevic not built")


@needs_native
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("ratio", RATIOS)
@pytest.mark.parametrize("mode", ["paper", "exact"])
def test_native_matches_torch(shape, ratio, mode):
    cfg = PreViCConfig(budget_mode=mode)
    x = _feats(shape, 7)
    ref = previc.select(x, ratio, cfg, backend="torch")
    nat = previc.select(x.numpy(), ratio, cfg, backend="native")
    a, b = set(ref.indices.tolist()), set(nat.indices.tolist())
    assert nat.target_tokens == ref.target_tokens
    assert nat.path == ref.path
    if ref.path == "previc":
        assert nat.anchor_frames == ref.anchor_frames
    jaccard = len(a & b) / max(1, len(a | b))
    # float32 summation order differs between the C loops and torch kernels; allow
    # boundary flips but require near-identical selections.
    assert jaccard >= 0.995, (jaccard, len(a ^ b))


@needs_native
def test_native_row_stride():
    x = _feats((6, 20, 16), 4).numpy()
    wide = np.concatenate([x, 1000 * np.random.default_rng(0).standard_normal((6, 20, 24))], -1)
    a = previc.select(x, 0.3, backend="native")
    b = _native.select_native(wide.astype(np.float32), 0.3, n_dim=16)
    assert np.array_equal(a.indices, b.indices)


GOLDEN = __import__("pathlib").Path(__file__).parent / "data" / "golden_method001.npz"


@pytest.mark.parametrize("backend", ["torch", "native"])
def test_matches_research_reference(backend):
    """Indices produced by the paper's research implementation (METHOD-001, full-D, fp32)."""

    if backend == "native" and not _native.available():
        pytest.skip("libprevic not built")
    data = np.load(GOLDEN)
    keys = sorted(k[:-4] for k in data.files if k.endswith("_idx"))
    assert keys
    for key in keys:
        f, t, d, r100, seed = data[f"{key}_meta"].tolist()
        x = torch.randn(int(f), int(t), int(d), generator=torch.Generator().manual_seed(int(seed)))
        arr = x.numpy() if backend == "native" else x
        sel = previc.select(arr, r100 / 100.0, backend=backend)
        got = np.asarray(sel.indices.tolist())
        np.testing.assert_array_equal(got, data[f"{key}_idx"], err_msg=key)


@pytest.mark.parametrize("shape", [(8, 150, 64), (16, 64, 256), (5, 299, 96)])
@pytest.mark.parametrize("ratio", [0.5, 0.3, 0.1])
def test_blocked_scoring_keeps_selection(monkeypatch, shape, ratio):
    """Scoring in row blocks (bounded temporary memory) selects the same tokens as all at once."""

    from previc import _torch_backend as tb

    x = torch.randn(*shape, generator=torch.Generator().manual_seed(sum(shape)))
    whole = previc.select(x, ratio, backend="torch")
    monkeypatch.setattr(tb, "_BLOCK_ELEMS", 1 << 12)  # forces many blocks
    blocked = previc.select(x, ratio, backend="torch")
    assert torch.equal(torch.as_tensor(whole.indices), torch.as_tensor(blocked.indices))
    assert whole.anchor_frames == blocked.anchor_frames


def test_blocked_scoring_matches_research_reference(monkeypatch):
    from previc import _torch_backend as tb

    monkeypatch.setattr(tb, "_BLOCK_ELEMS", 1 << 12)
    test_matches_research_reference("torch")
