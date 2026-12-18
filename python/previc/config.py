# Copyright 2026 Seungeon Lee
# SPDX-License-Identifier: Apache-2.0
"""PreViC configuration and selection result types."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

BudgetMode = Literal["paper", "exact"]

RATIO_MIN = 0.05
RATIO_MAX = 1.0


@dataclass(frozen=True)
class PreViCConfig:
    """Hyper-parameters of PreViC.

    The defaults are METHOD-001, the configuration evaluated in the paper:
    two anchor frames, 30% anchor budget share, 4-NN ridge reconstruction in the full
    feature dimension, and a floor of four kept tokens per frame.

    Attributes:
        n_anchors: number of anchor frames (R1). Frame 0 is always an anchor.
        anchor_share: fraction of the global budget reserved for anchor-frame tokens (R3),
            capped by the anchor pool size.
        knn: neighbours used for the ridge reconstruction residual (R2).
        min_keep_per_frame: every frame keeps at least this many tokens.
        budget_mode: ``"paper"`` reproduces METHOD-001 exactly; the realized token count can
            deviate from the target by the per-frame floor.  ``"exact"`` returns exactly
            :func:`target_count` tokens by trimming (or adding) the tokens whose score is
            closest to the selection boundary.  Use ``"exact"`` for runtimes that must size
            placeholder tokens before the visual encoder runs (vLLM, llama-server, ...).
        ridge_eps: base scale of the adaptive Tikhonov regulariser
            ``lambda = max(eps, eps * mean(diag(B B^T)))``.
    """

    n_anchors: int = 2
    anchor_share: float = 0.3
    knn: int = 4
    min_keep_per_frame: int = 4
    budget_mode: BudgetMode = "paper"
    ridge_eps: float = 1e-3

    def __post_init__(self) -> None:
        if int(self.n_anchors) < 1:
            raise ValueError("n_anchors must be >= 1")
        if not 0.0 <= float(self.anchor_share) <= 1.0:
            raise ValueError("anchor_share must be in [0, 1]")
        if int(self.knn) < 1:
            raise ValueError("knn must be >= 1")
        if int(self.min_keep_per_frame) < 0:
            raise ValueError("min_keep_per_frame must be >= 0")
        if self.budget_mode not in ("paper", "exact"):
            raise ValueError("budget_mode must be 'paper' or 'exact'")
        if not float(self.ridge_eps) > 0.0:
            raise ValueError("ridge_eps must be > 0")


def clamp_ratio(retain_ratio: float) -> float:
    """Clamp a requested retain ratio to the supported range [0.05, 1]."""

    r = float(retain_ratio)
    if not math.isfinite(r) or r <= 0.0:
        raise ValueError(f"retain_ratio must be a finite value in (0, 1], got {retain_ratio!r}")
    return max(RATIO_MIN, min(RATIO_MAX, r))


def target_count(
    n_frames: int, tokens_per_frame: int, retain_ratio: float, config: PreViCConfig | None = None
) -> int:
    """Number of visual tokens PreViC targets for an ``[F, T]`` input.

    ``min(F*T, max(min_keep*F, round(F*T*ratio)))`` with Python's round-half-to-even.
    In ``"exact"`` mode this is also the number of tokens returned, so runtimes can size
    placeholder tokens from ``(F, T, ratio)`` alone.
    """

    cfg = config or PreViCConfig()
    n = int(n_frames) * int(tokens_per_frame)
    if n <= 0:
        raise ValueError("n_frames and tokens_per_frame must be positive")
    k = max(cfg.min_keep_per_frame * int(n_frames), int(round(n * clamp_ratio(retain_ratio))))
    return min(k, n)


@dataclass(frozen=True)
class Selection:
    """Result of one PreViC selection.

    Attributes:
        indices: sorted flat indices into the ``F*T`` input tokens (int64 tensor/array).
        kept_per_frame: number of kept tokens in each frame.
        target_tokens: :func:`target_count` for this input.
        realized_tokens: ``len(indices)``.
        input_tokens: ``F*T``.
        n_frames, tokens_per_frame: input layout.
        anchor_frames: indices of the anchor frames (empty for identity selections).
        path: ``"previc"`` (temporal algorithm), ``"spatial_fallback"`` (single frame, i.e.
            image input: cosine-outlier top-K, not the temporal algorithm), or ``"identity"``.
        budget_mode: mode used.
    """

    indices: object
    kept_per_frame: tuple[int, ...]
    target_tokens: int
    realized_tokens: int
    input_tokens: int
    n_frames: int
    tokens_per_frame: int
    anchor_frames: tuple[int, ...] = field(default_factory=tuple)
    path: str = "previc"
    budget_mode: str = "paper"

    @property
    def realized_ratio(self) -> float:
        return self.realized_tokens / self.input_tokens
