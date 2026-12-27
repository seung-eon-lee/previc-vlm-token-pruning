# Copyright 2026 Seungeon Lee
# SPDX-License-Identifier: Apache-2.0
"""Drop-in PreViC for Hugging Face transformers (>= 5.20) vision-language models.

    model = previc.hf.wrap(model, retain_ratio=0.3)
    out = model.generate(**processor_outputs)        # output keeps the ORIGINAL prompt ids

How it works: before ``generate`` runs, the model's own vision encoder is called once, PreViC picks
the visual tokens to keep, the dropped placeholder tokens are removed from ``input_ids`` (and
``attention_mask`` / ``mm_token_type_ids``), and the kept features are handed to ``generate`` as
``mm_encoder_outputs`` so the vision tower is not run twice.  M-RoPE models (Qwen, GLM-4V) keep the
original 3-D position ids of the surviving tokens; 1-D RoPE models are re-indexed compactly.

For forward-only use (scoring, log-likelihood) call :func:`prune_inputs` and pass the result to
``model(**kwargs)``.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass, field
from typing import Any

import torch

from ..config import PreViCConfig, Selection
from .adapters import (
    Adapter,
    ItemLayout,
    get_adapter,
    register,
    supported_model_types,
)

__all__ = [
    "wrap",
    "unwrap",
    "chunk_vision",
    "unchunk_vision",
    "prune_inputs",
    "PruneReport",
    "Adapter",
    "ItemLayout",
    "register",
    "supported_model_types",
]



@dataclass
class PruneReport:
    """What :func:`prune_inputs` did to one batch."""

    selections: dict[str, list[Selection]] = field(default_factory=dict)
    input_length: int = 0
    pruned_length: int = 0
    visual_tokens_before: int = 0
    visual_tokens_after: int = 0
    keep_mask: torch.Tensor | None = None  # [B, L] over the ORIGINAL sequence (False = dropped/pad)

    @property
    def visual_keep_ratio(self) -> float:
        return self.visual_tokens_after / max(1, self.visual_tokens_before)


def _pad_id(model) -> int:
    # Some configs carry a pad id outside the vocabulary (SmolVLMConfig's default is 128002).
    vocab = getattr(model.get_input_embeddings(), "num_embeddings", None)

    def usable(pid) -> bool:
        return isinstance(pid, int) and pid >= 0 and (vocab is None or pid < vocab)

    for src in (getattr(model, "generation_config", None), model.config, getattr(model.config, "text_config", None)):
        pid = getattr(src, "pad_token_id", None) if src is not None else None
        if isinstance(pid, (list, tuple)) and pid:
            pid = pid[0]
        if usable(pid):
            return int(pid)
    return 0


@torch.no_grad()
def prune_inputs(
    model,
    inputs: dict[str, Any],
    retain_ratio: float,
    config: PreViCConfig | None = None,
    *,
    images: str = "auto",
    for_generate: bool = True,
    processor=None,
) -> tuple[dict[str, Any], PruneReport]:
    """Return new model kwargs with PreViC applied, plus a :class:`PruneReport`.

    Args:
        model: a supported ``*ForConditionalGeneration`` model.
        inputs: the processor output (``input_ids``, ``attention_mask``, pixel tensors, grids,
            ``mm_token_type_ids``...).  Not modified.
        retain_ratio: fraction of visual tokens to keep per video.
        images: ``"auto"`` prunes images with the spatial fallback only when the batch has no
            video; ``"fallback"`` always prunes images; ``"keep"`` never does.
        for_generate: M-RoPE models get 4-row ``position_ids`` (text row + 3 rope rows) as
            ``generate`` expects; with ``False`` the 3 rope rows are returned for ``forward``.
        processor: the model's processor; required by families that mark video frames only in
            text (InternVL, SmolVLM2), ignored otherwise.
    """

    cfg = config or PreViCConfig()
    adapter = get_adapter(model)
    if inputs.get("input_ids") is None:
        raise ValueError("PreViC needs input_ids (inputs_embeds-only calls are not supported)")
    kw = dict(inputs)
    input_ids: torch.Tensor = kw["input_ids"]
    bsz, seqlen = input_ids.shape
    device = input_ids.device
    attn = kw.get("attention_mask")
    if attn is None:
        attn = torch.ones_like(input_ids)
    report = PruneReport(input_length=seqlen)

    groups = adapter.groups(model, kw, images=images, processor=processor)
    if not any(g.layouts is not None and any(l.prune for l in g.layouts) for g in groups):
        report.pruned_length = seqlen
        return kw, report

    full_pos = adapter.full_positions(model, kw) if adapter.position_kind == "mrope" else None

    from .. import select

    drop = torch.zeros_like(input_ids, dtype=torch.bool)
    mm_outputs = dict(kw.get("mm_encoder_outputs") or {})
    for g in groups:
        kw.pop(g.pixel_key, None)
        for k in g.drop_keys:
            kw.pop(k, None)
        if g.layouts is None:  # encoded once, passed through untouched
            mm_outputs[g.key] = g.enc
            continue
        if len(g.rows) != len(g.layouts):
            raise RuntimeError(f"{g.key}: {len(g.rows)} feature items vs {len(g.layouts)} layouts")
        where = (input_ids == g.token_id).nonzero(as_tuple=False)  # row-major == placeholder order
        need = sum(lay.n_tokens for lay in g.layouts)
        if where.shape[0] != need:
            raise RuntimeError(f"{g.key}: {where.shape[0]} placeholder tokens vs {need} feature rows")
        keep_rows, offset = [], 0
        for r, lay in zip(g.rows, g.layouts):
            if int(r.shape[0]) != lay.n_tokens:
                raise RuntimeError(f"{g.key}: item has {r.shape[0]} rows, layout says {lay.n_tokens}")
            if not lay.prune:
                keep = torch.arange(lay.n_tokens, device=r.device)
            else:
                n_content = lay.n_frames * lay.tokens_per_frame
                feats = r[:n_content].reshape(lay.n_frames, lay.tokens_per_frame, -1)
                sel = select(feats, retain_ratio, cfg, backend="torch")
                keep = sel.indices.to(r.device)
                if lay.n_suffix:
                    keep = torch.cat([keep, torch.arange(n_content, lay.n_tokens, device=r.device)])
                report.selections.setdefault(lay.kind, []).append(sel)
                item_where = where[offset : offset + lay.n_tokens]
                dropped = torch.ones(lay.n_tokens, dtype=torch.bool, device=device)
                dropped[keep.to(device)] = False
                drop[item_where[dropped, 0], item_where[dropped, 1]] = True
                report.visual_tokens_before += lay.n_tokens
                report.visual_tokens_after += int(keep.numel())
            keep_rows.append(keep)
            offset += lay.n_tokens
        mm_outputs[g.key] = adapter.rebuild_group(g, keep_rows)
    kw["mm_encoder_outputs"] = mm_outputs

    # ---- rebuild the token sequence (left padded) -----------------------------------------------
    valid = attn.bool() & ~drop
    report.keep_mask = valid
    lengths = valid.sum(-1)
    new_len = int(lengths.max())
    pad = _pad_id(model)
    new_ids = torch.full((bsz, new_len), pad, dtype=input_ids.dtype, device=device)
    new_attn = torch.zeros((bsz, new_len), dtype=attn.dtype, device=device)
    seq_keys = [k for k in ("mm_token_type_ids", "token_type_ids") if isinstance(kw.get(k), torch.Tensor)]
    seq_keys = [k for k in seq_keys if kw[k].shape == input_ids.shape]
    new_seq = {k: torch.zeros((bsz, new_len), dtype=kw[k].dtype, device=device) for k in seq_keys}
    new_pos = None
    if full_pos is not None:
        new_pos = torch.ones((3, bsz, new_len), dtype=full_pos.dtype, device=device)
        deltas = torch.zeros((bsz, 1), dtype=torch.long, device=device)
    for b in range(bsz):
        cols = valid[b].nonzero(as_tuple=True)[0]
        n = int(cols.numel())
        start = new_len - n
        new_ids[b, start:] = input_ids[b, cols]
        new_attn[b, start:] = 1
        for k in seq_keys:
            new_seq[k][b, start:] = kw[k][b, cols.to(kw[k].device)]
        if new_pos is not None:
            p = full_pos[:, b, cols.to(full_pos.device)].to(device)
            new_pos[:, b, start:] = p
            deltas[b, 0] = int(p.max()) + 1 - n if n else 0
    kw["input_ids"] = new_ids
    kw["attention_mask"] = new_attn
    kw.update(new_seq)
    if new_pos is not None:
        if for_generate:
            text_row = (new_attn.long().cumsum(-1) - 1).masked_fill(new_attn == 0, 0)
            kw["position_ids"] = torch.cat([text_row[None], new_pos], dim=0)
        else:
            kw["position_ids"] = new_pos
        base = adapter.base_model(model)
        if hasattr(base, "rope_deltas"):
            base.rope_deltas = deltas
    else:
        # 1-D RoPE: compact positions over the surviving tokens (what generate() would build).
        kw["position_ids"] = (new_attn.long().cumsum(-1) - 1).clamp(min=0)
    report.pruned_length = new_len
    return kw, report


def _pseudo_item_outputs(kw: dict) -> bool:
    """True if some pruned entry packs several items into one [1, N, D] tensor (LLaVA-OneVision
    with unequal kept counts, InternVL): generate() cannot regroup those per batch row."""

    for out in (kw.get("mm_encoder_outputs") or {}).values():
        pooled = getattr(out, "pooler_output", None)
        if isinstance(pooled, torch.Tensor) and pooled.dim() == 3 and pooled.shape[0] == 1:
            return True
    return False


def wrap(
    model,
    retain_ratio: float = 0.3,
    config: PreViCConfig | None = None,
    *,
    images: str = "auto",
    processor=None,
):
    """Make ``model.generate`` apply PreViC.  Returns the same model object.

    ``processor`` is only needed for families that mark video frames in text (InternVL, SmolVLM2).

    Per call you can pass ``previc_ratio=...`` (``None`` or ``1.0`` disables pruning) to
    ``generate``.  The last :class:`PruneReport` is stored in ``model.previc_last_report``.
    """

    get_adapter(model)  # fail early for unsupported families
    if getattr(model, "_previc_original_generate", None) is None:
        model._previc_original_generate = model.generate
    original = model._previc_original_generate
    model.previc_config = config or PreViCConfig()
    model.previc_retain_ratio = float(retain_ratio)
    model.previc_images = images
    model.previc_processor = processor

    @functools.wraps(original)
    def generate(*args, previc_ratio: float | None = "default", **kwargs):
        ratio = model.previc_retain_ratio if previc_ratio == "default" else previc_ratio
        if args:
            if "input_ids" in kwargs:
                raise TypeError("input_ids given twice")
            kwargs["input_ids"] = args[0]
            args = args[1:]
        if "inputs" in kwargs and "input_ids" not in kwargs:
            kwargs["input_ids"] = kwargs.pop("inputs")
        if ratio is None or float(ratio) >= 1.0 or kwargs.get("input_ids") is None:
            model.previc_last_report = None
            return original(*args, **kwargs)
        orig_ids = kwargs["input_ids"]
        new_kwargs, report = prune_inputs(
            model, kwargs, float(ratio), model.previc_config, images=model.previc_images,
            processor=model.previc_processor,
        )
        model.previc_last_report = report
        expand = max(int(kwargs.get("num_beams", 1) or 1), int(kwargs.get("num_return_sequences", 1) or 1))
        gc = kwargs.get("generation_config") or getattr(model, "generation_config", None)
        if gc is not None:
            expand = max(expand, int(getattr(gc, "num_beams", 1) or 1), int(getattr(gc, "num_return_sequences", 1) or 1))
        if expand > 1 and orig_ids.shape[0] > 1 and _pseudo_item_outputs(new_kwargs):
            raise NotImplementedError(
                "PreViC: for this model family, beam search / num_return_sequences with batch size > 1 "
                "is not supported after pruning (kept-token counts differ per item). Use batch size 1"
                " (or, for LLaVA-OneVision, PreViCConfig(budget_mode='exact'))."
            )
        out = original(*args, **new_kwargs)
        return _restore_prompt(out, orig_ids, report.pruned_length)

    model.generate = generate
    return model


def _restore_prompt(out, orig_ids: torch.Tensor, pruned_len: int):
    """Swap the pruned prompt in the returned sequences for the caller's original ``input_ids``."""

    seqs = out if isinstance(out, torch.Tensor) else getattr(out, "sequences", None)
    if seqs is None or seqs.dim() != 2:
        return out
    rep = seqs.shape[0] // orig_ids.shape[0]
    prompt = orig_ids.repeat_interleave(rep, dim=0).to(seqs.device)
    full = torch.cat([prompt, seqs[:, pruned_len:]], dim=1)
    if isinstance(out, torch.Tensor):
        return full
    out.sequences = full
    return out


def unwrap(model):
    """Undo :func:`wrap`."""

    orig = getattr(model, "_previc_original_generate", None)
    if orig is not None:
        model.generate = orig
        del model._previc_original_generate
    return model


# Vision towers whose attention never crosses temporal units (per-frame cu_seqlens and windows):
# encoding a video a few temporal units at a time is the same computation as all at once.
_CHUNKABLE = ("qwen2_vl", "qwen2_5_vl", "qwen3_vl", "qwen3_vl_moe")


def chunk_vision(model, units: int = 1):
    """Run the vision tower ``units`` temporal units at a time to bound its peak memory.

    One temporal unit is ``temporal_patch_size`` frames (2 for Qwen).  The vision encoder's
    temporary buffers then cover one unit instead of the whole video, so the peak of a ``generate``
    call follows the language model, which PreViC shrinks.  It is independent of PreViC: it also
    applies to unpruned calls.  In fp32 the features match the all-at-once encoder to float
    rounding; in bf16 rounding accumulates differently through the vision layers, so features
    and answers can differ slightly (see docs/memory.md).  Returns the model; undo with
    :func:`unchunk_vision`.
    """

    mtype = getattr(model.config, "model_type", None)
    if mtype not in _CHUNKABLE:
        raise NotImplementedError(f"chunk_vision supports {_CHUNKABLE}, not {mtype!r}")
    if units < 1:
        raise ValueError("units must be >= 1")
    vis = model.model.visual
    full = getattr(vis, "_previc_full_forward", None) or vis.forward
    vis._previc_full_forward = full

    def forward(hidden_states, grid_thw, **kwargs):
        outs, offset = [], 0
        for t, h, w in grid_thw.tolist():
            for start in range(0, t, units):
                tc = min(units, t - start)
                n = tc * h * w
                outs.append(full(hidden_states[offset:offset + n], grid_thw.new_tensor([[tc, h, w]]), **kwargs))
                offset += n
        if len(outs) == 1:
            return outs[0]
        out = outs[0]
        for key in ("last_hidden_state", "pooler_output"):
            if torch.is_tensor(getattr(out, key, None)):
                setattr(out, key, torch.cat([getattr(o, key) for o in outs]))
        if getattr(out, "deepstack_features", None) is not None:  # Qwen3-VL
            out.deepstack_features = [torch.cat(fs) for fs in zip(*(o.deepstack_features for o in outs))]
        return out

    vis.forward = forward
    return model


def unchunk_vision(model):
    """Undo :func:`chunk_vision`."""

    vis = model.model.visual
    full = getattr(vis, "_previc_full_forward", None)
    if full is not None:
        vis.forward = full
        del vis._previc_full_forward
    return model

