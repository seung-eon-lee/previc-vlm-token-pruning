# Copyright 2026 Seungeon Lee
# SPDX-License-Identifier: Apache-2.0
"""ctypes binding to the C core (``libprevic``), used for numpy / CPU inputs.

The shared library is searched in this package directory first, then via ``PREVIC_LIBRARY``.
"""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path

import numpy as np

from .config import PreViCConfig, Selection, clamp_ratio



class _Params(ctypes.Structure):
    _fields_ = [
        ("retain_ratio", ctypes.c_double),
        ("n_anchors", ctypes.c_int32),
        ("anchor_share", ctypes.c_double),
        ("knn", ctypes.c_int32),
        ("min_keep_per_frame", ctypes.c_int32),
        ("ridge_eps", ctypes.c_double),
        ("budget_mode", ctypes.c_int32),
        ("n_threads", ctypes.c_int32),
    ]


class _Report(ctypes.Structure):
    _fields_ = [
        ("target_tokens", ctypes.c_int32),
        ("realized_tokens", ctypes.c_int32),
        ("input_tokens", ctypes.c_int32),
        ("path", ctypes.c_int32),
        ("n_anchor_frames", ctypes.c_int32),
        ("anchor_frames", ctypes.c_int32 * 16),
    ]


_LIB = None
_PATH_NAMES = {0: "previc", 1: "spatial_fallback", 2: "identity"}


def _lib_names() -> list[str]:
    if sys.platform == "darwin":
        return ["libprevic.dylib"]
    if sys.platform == "win32":
        return ["previc.dll", "libprevic.dll"]
    return ["libprevic.so"]


def load_library() -> ctypes.CDLL:
    """Load ``libprevic`` (raises ``OSError`` if it is not available)."""

    global _LIB
    if _LIB is not None:
        return _LIB
    candidates = []
    env = os.environ.get("PREVIC_LIBRARY")
    if env:
        candidates.append(Path(env))
    here = Path(__file__).resolve().parent
    candidates += [here / n for n in _lib_names()]
    for c in candidates:
        if c.is_file():
            lib = ctypes.CDLL(str(c))
            lib.previc_select.restype = ctypes.c_int32
            lib.previc_select.argtypes = [
                ctypes.POINTER(ctypes.c_float), ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
                ctypes.c_int32, ctypes.POINTER(_Params), ctypes.POINTER(ctypes.c_int32),
                ctypes.c_int32, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(_Report),
            ]
            lib.previc_max_keep.restype = ctypes.c_int32
            lib.previc_max_keep.argtypes = [ctypes.c_int32, ctypes.c_int32, ctypes.POINTER(_Params)]
            lib.previc_target_count.restype = ctypes.c_int32
            lib.previc_target_count.argtypes = [ctypes.c_int32, ctypes.c_int32, ctypes.POINTER(_Params)]
            lib.previc_version_string.restype = ctypes.c_char_p
            _LIB = lib
            return lib
    raise OSError(
        "libprevic not found; build it with `pip install .` or CMake and/or set PREVIC_LIBRARY"
    )


def available() -> bool:
    try:
        load_library()
        return True
    except OSError:
        return False


def _params(cfg: PreViCConfig, retain_ratio: float, n_threads: int) -> _Params:
    return _Params(
        retain_ratio=float(retain_ratio),
        n_anchors=int(cfg.n_anchors),
        anchor_share=float(cfg.anchor_share),
        knn=int(cfg.knn),
        min_keep_per_frame=int(cfg.min_keep_per_frame),
        ridge_eps=float(cfg.ridge_eps),
        budget_mode=1 if cfg.budget_mode == "exact" else 0,
        n_threads=int(n_threads),
    )


def select_native(
    features: np.ndarray,
    retain_ratio: float,
    config: PreViCConfig | None = None,
    *,
    n_dim: int | None = None,
    n_threads: int = 0,
) -> Selection:
    """Run the C core on a ``[F, T, row]`` float array (scores use the first ``n_dim`` columns)."""

    cfg = config or PreViCConfig()
    clamp_ratio(retain_ratio)
    lib = load_library()
    x = np.ascontiguousarray(features, dtype=np.float32)
    if x.ndim != 3:
        raise ValueError("features must have shape [F, T, D]")
    n_frames, n_tok, row = (int(s) for s in x.shape)
    dim = row if n_dim is None else int(n_dim)
    p = _params(cfg, retain_ratio, n_threads)
    cap = lib.previc_max_keep(n_frames, n_tok, ctypes.byref(p))
    if cap < 0:
        raise ValueError("invalid PreViC arguments")
    idx = np.empty(cap, dtype=np.int32)
    per = np.empty(n_frames, dtype=np.int32)
    rep = _Report()
    n = lib.previc_select(
        x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), n_frames, n_tok, dim, row,
        ctypes.byref(p), idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), cap,
        per.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), ctypes.byref(rep),
    )
    if n < 0:
        raise RuntimeError(f"previc_select failed with status {n}")
    anchors = tuple(int(a) for a in rep.anchor_frames[: min(rep.n_anchor_frames, 16)])
    path = _PATH_NAMES.get(rep.path, "previc")
    return Selection(
        indices=idx[:n].astype(np.int64),
        kept_per_frame=tuple(int(v) for v in per),
        target_tokens=int(rep.target_tokens),
        realized_tokens=int(n),
        input_tokens=n_frames * n_tok,
        n_frames=n_frames,
        tokens_per_frame=n_tok,
        anchor_frames=() if path == "identity" else anchors,
        path=path,
        budget_mode=cfg.budget_mode,
    )
