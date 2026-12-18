# Copyright 2026 Seungeon Lee
# SPDX-License-Identifier: Apache-2.0
"""PreViC: Predictive Visual Compression -- training-free visual token pruning for video VLMs.

Quick start::

    import torch, previc
    feats = torch.randn(16, 196, 896)            # [frames, tokens/frame, hidden] post-projector
    sel = previc.select(feats, retain_ratio=0.3)  # Selection(indices=..., realized_tokens=...)
    kept = previc.prune(feats, retain_ratio=0.3)  # [K, 896]

Hugging Face models::

    model = previc.hf.wrap(model, retain_ratio=0.3)
    out = model.generate(**inputs)
"""

from __future__ import annotations

from typing import Any, Sequence

from .config import PreViCConfig, Selection, clamp_ratio, target_count

__version__ = "0.1.0"
__all__ = [
    "PreViCConfig",
    "Selection",
    "select",
    "prune",
    "target_count",
    "clamp_ratio",
    "__version__",
]


def _as_frames(features: Any, tokens_per_frame: int | None):
    shape = tuple(features.shape)
    if len(shape) == 3:
        if tokens_per_frame is not None and int(tokens_per_frame) != shape[1]:
            raise ValueError("tokens_per_frame disagrees with features.shape[1]")
        return features
    if len(shape) == 2:
        if tokens_per_frame is None:
            raise ValueError("flat [N, D] features need tokens_per_frame")
        t = int(tokens_per_frame)
        if t <= 0 or shape[0] % t:
            raise ValueError("N must be divisible by tokens_per_frame")
        return features.reshape(shape[0] // t, t, shape[1])
    raise ValueError("features must be [F, T, D] or [N, D]")


def select(
    features: Any,
    retain_ratio: float,
    config: PreViCConfig | None = None,
    *,
    tokens_per_frame: int | None = None,
    backend: str = "auto",
    **kwargs: Any,
) -> Selection:
    """Choose which visual tokens of one video to keep.

    Args:
        features: post-projector visual tokens, ``[F, T, D]`` (or ``[F*T, D]`` together with
            ``tokens_per_frame``) as a ``torch.Tensor`` or ``numpy.ndarray``.  A single frame
            (an image) uses the spatial fallback path.
        retain_ratio: fraction of tokens to keep, in (0, 1]; clamped to [0.05, 1].
        config: :class:`PreViCConfig` (defaults reproduce the paper).
        backend: ``"torch"`` (reference, CPU/GPU), ``"native"`` (C core via ctypes, CPU) or
            ``"auto"`` (torch for tensors, native for numpy arrays when available).

    Returns:
        :class:`Selection` with sorted flat ``indices`` (same array type as the input).
    """

    cfg = config or PreViCConfig()
    is_numpy = type(features).__module__.startswith("numpy")
    if backend == "auto":
        if is_numpy:
            from . import _native

            backend = "native" if _native.available() else "torch"
        else:
            backend = "torch"
    if backend == "native":
        import numpy as np

        from ._native import select_native

        arr = features if is_numpy else features.detach().float().cpu().numpy()
        sel = select_native(np.asarray(_as_frames(arr, tokens_per_frame)), retain_ratio, cfg, **kwargs)
        if not is_numpy:
            import torch

            sel = _replace_indices(sel, torch.as_tensor(sel.indices, device=features.device))
        return sel
    if backend == "torch":
        import torch

        from ._torch_backend import select_torch

        t = torch.as_tensor(features) if is_numpy else features
        sel = select_torch(_as_frames(t, tokens_per_frame), retain_ratio, cfg)
        if is_numpy:
            sel = _replace_indices(sel, sel.indices.cpu().numpy())
        return sel
    raise ValueError(f"unknown backend {backend!r}")


def _replace_indices(sel: Selection, indices: Any) -> Selection:
    from dataclasses import replace

    return replace(sel, indices=indices)


def prune(
    features: Any,
    retain_ratio: float,
    config: PreViCConfig | None = None,
    *,
    tokens_per_frame: int | None = None,
    backend: str = "auto",
    return_selection: bool = False,
):
    """Return the kept tokens ``[K, D]`` in original (frame, token) order."""

    frames = _as_frames(features, tokens_per_frame)
    sel = select(frames, retain_ratio, config, backend=backend)
    flat = frames.reshape(-1, frames.shape[-1])
    kept = flat[sel.indices]
    return (kept, sel) if return_selection else kept


def select_batch(
    videos: Sequence[Any], retain_ratio: float, config: PreViCConfig | None = None, **kwargs: Any
) -> list[Selection]:
    """Run :func:`select` independently on each video of a batch (videos may differ in shape)."""

    return [select(v, retain_ratio, config, **kwargs) for v in videos]


def __getattr__(name: str):  # lazy submodules
    if name == "hf":
        import importlib

        return importlib.import_module(".hf", __name__)
    raise AttributeError(name)
