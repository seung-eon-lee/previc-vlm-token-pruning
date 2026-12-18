# Copyright 2026 Seungeon Lee
# SPDX-License-Identifier: Apache-2.0
"""Reference PreViC implementation in PyTorch (CPU or GPU).

This reproduces the selection of the paper's fixed configuration (METHOD-001) with two
deliberate, documented differences from the research script:

* Ties in the final top-K selections are broken deterministically (lower index wins) by a
  stable sort instead of ``torch.topk``'s implementation-defined order.  Without exact ties
  the selected set is identical.
* ``budget_mode="exact"`` is an addition (see :class:`previc.PreViCConfig`).

All scoring runs in float32; the returned indices refer to the caller's tensor.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .config import PreViCConfig, Selection, clamp_ratio, target_count


def _topk_stable(scores: torch.Tensor, k: int) -> torch.Tensor:
    """Indices of the k largest scores; ties broken towards the lower index. Sorted ascending."""

    if k <= 0:
        return torch.empty(0, dtype=torch.long, device=scores.device)
    order = torch.sort(scores, descending=True, stable=True).indices[:k]
    return torch.sort(order).values


# Temporary memory of the scoring steps is bounded by processing rows in blocks of about this many
# float32 elements (16 MiB per temporary). Each row goes through the same operations as without
# blocks; tests check that the selected tokens do not change.
_BLOCK_ELEMS = 1 << 22


def _select_anchor_frames(V: torch.Tensor, n_anchors: int) -> torch.Tensor:
    n_frames, n_tok, dim = V.shape
    novelty = torch.empty(n_frames, device=V.device, dtype=V.dtype)
    novelty[0] = float("inf")
    step = max(1, _BLOCK_ELEMS // max(1, n_tok * dim))
    for s in range(1, n_frames, step):
        e = min(n_frames, s + step)
        novelty[s:e] = (V[s:e] - V[s - 1:e - 1]).pow(2).sum(dim=-1).mean(dim=-1)
    return _topk_stable(novelty, min(n_anchors, n_frames))


def _knn_residual(targets: torch.Tensor, pool: torch.Tensor, k: int, eps: float) -> torch.Tensor:
    """Ridge reconstruction residual of each target from its k cosine-nearest pool tokens."""

    n_pool = pool.shape[0]
    if n_pool == 0:
        return targets.norm(dim=-1)
    k = min(k, n_pool)
    pool_n = F.normalize(pool, dim=-1).t()
    step = max(1, _BLOCK_ELEMS // max(1, k * targets.shape[-1], n_pool))
    if step >= targets.shape[0]:
        return _knn_residual_block(targets, pool, pool_n, k, eps)
    out = torch.empty(targets.shape[0], device=targets.device, dtype=targets.dtype)
    for s in range(0, targets.shape[0], step):
        out[s:s + step] = _knn_residual_block(targets[s:s + step], pool, pool_n, k, eps)
    return out


def _knn_residual_block(targets, pool, pool_n, k: int, eps: float) -> torch.Tensor:
    sims = F.normalize(targets, dim=-1) @ pool_n
    knn_idx = torch.topk(sims, k, dim=-1).indices  # neighbour SET matters, not its order
    del sims
    basis = pool[knn_idx]  # [N, k, D]
    gram = basis @ basis.transpose(-1, -2)  # [N, k, k]
    proj = (basis * targets.unsqueeze(1)).sum(dim=-1)  # [N, k]
    lam = (eps * torch.diagonal(gram, dim1=-2, dim2=-1).mean(dim=-1)).clamp_min(eps)
    gram = gram + lam[:, None, None] * torch.eye(k, device=gram.device, dtype=gram.dtype)
    coeffs, info = torch.linalg.solve_ex(gram, proj.unsqueeze(-1))
    if bool((info != 0).any()):
        bad = info != 0
        coeffs[bad] = torch.linalg.pinv(gram[bad]) @ proj[bad].unsqueeze(-1)
    pred = (coeffs * basis).sum(dim=1)
    return (targets - pred).norm(dim=-1)


def _spatial_fallback(V: torch.Tensor, k_target: int, min_keep: int) -> torch.Tensor:
    """Single-frame (image) path: cosine distance to the mean token, top-K."""

    frame = V[0]
    t = frame.shape[0]
    v_n = F.normalize(frame, dim=-1)
    m_n = F.normalize(frame.mean(0, keepdim=True), dim=-1)
    score = (1.0 - (v_n * m_n).sum(dim=-1)).clamp_min(0.0)
    k = min(max(min_keep, k_target), t)
    return _topk_stable(score, k)


@torch.no_grad()
def select_torch(
    features: torch.Tensor,
    retain_ratio: float,
    config: PreViCConfig | None = None,
) -> Selection:
    """Run PreViC on one ``[F, T, D]`` tensor. Returns a :class:`Selection` on ``features.device``."""

    cfg = config or PreViCConfig()
    if features.dim() != 3:
        raise ValueError("features must have shape [F, T, D]")
    n_frames, n_tok, _ = features.shape
    if n_frames < 1 or n_tok < 1:
        raise ValueError("features must have at least one frame and one token")
    if not bool(torch.isfinite(features).all()):
        raise ValueError("features must be finite")
    device = features.device
    n_in = n_frames * n_tok
    k_total = target_count(n_frames, n_tok, retain_ratio, cfg)
    clamp_ratio(retain_ratio)

    def _result(indices: torch.Tensor, anchors: tuple[int, ...], path: str) -> Selection:
        per_frame = torch.bincount(indices // n_tok, minlength=n_frames)
        return Selection(
            indices=indices,
            kept_per_frame=tuple(int(x) for x in per_frame.tolist()),
            target_tokens=k_total,
            realized_tokens=int(indices.numel()),
            input_tokens=n_in,
            n_frames=n_frames,
            tokens_per_frame=n_tok,
            anchor_frames=anchors,
            path=path,
            budget_mode=cfg.budget_mode,
        )

    if k_total >= n_in:
        return _result(torch.arange(n_in, device=device), (), "identity")

    V = features.float()
    if n_frames == 1:
        return _result(_spatial_fallback(V, k_total, cfg.min_keep_per_frame), (0,), "spatial_fallback")

    # R1 -- anchor frames by temporal novelty.
    anchor_idx = _select_anchor_frames(V, cfg.n_anchors)
    n_anchor_frames = int(anchor_idx.numel())
    is_anchor = torch.zeros(n_frames, dtype=torch.bool, device=device)
    is_anchor[anchor_idx] = True

    # R3 -- budget split, capped by the anchor pool size.
    pool_size = n_anchor_frames * n_tok
    k_anchor = min(int(round(cfg.anchor_share * k_total)), pool_size)
    k_pred = k_total - k_anchor

    keep = torch.zeros(n_frames, n_tok, dtype=torch.bool, device=device)
    pool = V[anchor_idx].reshape(-1, V.shape[-1])
    anchor_score = (pool - pool.mean(dim=0, keepdim=True)).norm(dim=-1)  # [A*T]
    if k_anchor >= pool_size:
        keep[anchor_idx] = True
    else:
        top_a = _topk_stable(anchor_score, k_anchor)
        keep[anchor_idx[top_a // n_tok], top_a % n_tok] = True

    # R2 -- predictive residual of non-anchor tokens w.r.t. the anchor pool.
    nonanchor = torch.nonzero(~is_anchor, as_tuple=True)[0]
    residual = None
    if nonanchor.numel() > 0:
        targets = V[nonanchor].reshape(-1, V.shape[-1])
        residual = _knn_residual(targets, pool, cfg.knn, cfg.ridge_eps)
        if k_pred > 0:
            top_p = _topk_stable(residual, min(k_pred, residual.numel()))
            keep[nonanchor[top_p // n_tok], top_p % n_tok] = True

    # Per-frame floor (METHOD-001: fills the FIRST unkept positions of short frames).
    floor = cfg.min_keep_per_frame
    if floor > 0:
        counts = keep.sum(dim=1)
        need = (floor - counts).clamp_min(0)
        if bool((need > 0).any()):
            unkept_rank = torch.cumsum((~keep).to(torch.int64), dim=1)  # 1-based rank among unkept
            keep |= (~keep) & (unkept_rank <= need[:, None])

    if cfg.budget_mode == "exact":
        keep = _enforce_exact(keep, k_total, is_anchor, anchor_idx, anchor_score, nonanchor, residual, floor)

    indices = torch.nonzero(keep.reshape(-1), as_tuple=True)[0]
    anchors = tuple(int(x) for x in anchor_idx.tolist())
    return _result(indices, anchors, "previc")


def _enforce_exact(
    keep: torch.Tensor,
    k_total: int,
    is_anchor: torch.Tensor,
    anchor_idx: torch.Tensor,
    anchor_score: torch.Tensor,
    nonanchor: torch.Tensor,
    residual: torch.Tensor | None,
    floor: int,
) -> torch.Tensor:
    """Make the kept count exactly ``k_total`` by editing tokens nearest the selection boundary.

    Over budget: drop kept non-anchor tokens with the smallest residual, then kept anchor
    tokens with the smallest anchor score, never taking a frame below the per-frame floor.
    Under budget: add unkept non-anchor tokens with the largest residual, then unkept anchor
    tokens with the largest anchor score.
    """

    n_frames, n_tok = keep.shape
    device = keep.device
    # Flat score per token in two tiers: non-anchor tokens use the residual, anchor tokens
    # use the anchor score.  Tier order is fixed; scores are only compared within a tier.
    score = torch.zeros(n_frames, n_tok, dtype=torch.float32, device=device)
    if residual is not None:
        score[nonanchor] = residual.reshape(-1, n_tok).float()
    score[anchor_idx] = anchor_score.reshape(-1, n_tok).float()
    tiers_drop = [~is_anchor, is_anchor]

    diff = int(keep.sum()) - k_total
    if diff > 0:
        counts = keep.sum(dim=1).clone()
        for tier in tiers_drop:
            if diff == 0:
                break
            cand = keep & tier[:, None]
            flat = torch.nonzero(cand.reshape(-1), as_tuple=True)[0]
            if flat.numel() == 0:
                continue
            vals = score.reshape(-1)[flat]
            order = flat[torch.sort(vals, stable=True).indices]  # ascending score: boundary first
            for f in order.tolist():
                if diff == 0:
                    break
                fi = f // n_tok
                if counts[fi] > floor:
                    keep.view(-1)[f] = False
                    counts[fi] -= 1
                    diff -= 1
    elif diff < 0:
        need = -diff
        for tier in tiers_drop:
            if need == 0:
                break
            cand = (~keep) & tier[:, None]
            flat = torch.nonzero(cand.reshape(-1), as_tuple=True)[0]
            if flat.numel() == 0:
                continue
            vals = score.reshape(-1)[flat]
            order = flat[torch.sort(vals, descending=True, stable=True).indices[:need]]
            keep.view(-1)[order] = True
            need -= int(order.numel())
    return keep
