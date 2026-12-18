# Copyright 2026 Seungeon Lee
# SPDX-License-Identifier: Apache-2.0
"""Drop-in PreViC for Hugging Face transformers (>= 5.18) vision-language models.

    model = previc.hf.wrap(model, retain_ratio=0.3)
    out = model.generate(**processor_outputs)        # output keeps the ORIGINAL prompt ids

How it works: before ``generate`` runs, the model's own vision encoder is called once, PreViC picks
the visual tokens to keep, the dropped placeholder tokens are removed from ``input_ids`` (and
``attention_mask`` / ``mm_token_type_ids``), and the kept features are handed to ``generate`` as
``mm_encoder_outputs`` so the vision tower is not run twice.  M-RoPE models (Qwen) keep the
original 3-D position ids of the surviving tokens; 1-D RoPE models are re-indexed compactly.

For forward-only use (scoring, log-likelihood) call :func:`prune_inputs` and pass the result to
``model(**kwargs)``.
"""

from __future__ import annotations

import functools
import warnings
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
    "prune_inputs",
    "PruneReport",
    "Adapter",
    "ItemLayout",
    "register",
    "supported_model_types",
]

_PIXEL_KEYS = {"video": "pixel_values_videos", "image": "pixel_values"}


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


def _modalities_to_prune(adapter: Adapter, inputs: dict, images: str) -> list[str]:
    has_video = inputs.get("pixel_values_videos") is not None
    has_image = inputs.get("pixel_values") is not None
    mods = ["video"] if has_video else []
    if has_image and (images == "fallback" or (images == "auto" and not has_video)):
        if adapter.supports_images:
            mods.insert(0, "image")
        elif images == "fallback" or not has_video:
            warnings.warn(
                f"PreViC: image token pruning is not supported for {type(adapter).__name__}; "
                "images are passed through unpruned",
                stacklevel=3,
            )
    return mods


def _pad_id(model) -> int:
    for src in (getattr(model, "generation_config", None), model.config, getattr(model.config, "text_config", None)):
        pid = getattr(src, "pad_token_id", None) if src is not None else None
        if isinstance(pid, int):
            return pid
        if isinstance(pid, (list, tuple)) and pid:
            return int(pid[0])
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

    mods = _modalities_to_prune(adapter, kw, images)
    if not mods:
        report.pruned_length = seqlen
        return kw, report

    full_pos = adapter.full_positions(model, kw) if adapter.position_kind == "mrope" else None

    drop = torch.zeros_like(input_ids, dtype=torch.bool)
    mm_outputs = dict(kw.get("mm_encoder_outputs") or {})
    for mod in mods:
        enc = adapter.encode(model, kw, mod)
        layouts = adapter.video_items(model, kw, enc) if mod == "video" else adapter.image_items(model, kw, enc)
        rows = adapter.item_rows(enc, mod)
        if len(rows) != len(layouts):
            raise RuntimeError(f"{mod}: {len(rows)} feature items vs {len(layouts)} layouts")
        tid = adapter.token_id(model, mod)
        where = (input_ids == tid).nonzero(as_tuple=False)  # row-major == placeholder order
        need = sum(lay.n_tokens for lay in layouts)
        if where.shape[0] != need:
            raise RuntimeError(f"{mod}: {where.shape[0]} placeholder tokens vs {need} feature rows")
        keep_rows, sels, offset = [], [], 0
        for r, lay in zip(rows, layouts):
            n_content = lay.n_frames * lay.tokens_per_frame
            if int(r.shape[0]) != lay.n_tokens:
                raise RuntimeError(f"{mod}: item has {r.shape[0]} rows, layout says {lay.n_tokens}")
            feats = r[:n_content].reshape(lay.n_frames, lay.tokens_per_frame, -1)
            from .. import select

            sel = select(feats, retain_ratio, cfg, backend="torch")
            keep = sel.indices.to(r.device)
            if lay.n_suffix:
                keep = torch.cat([keep, torch.arange(n_content, lay.n_tokens, device=r.device)])
            item_where = where[offset : offset + lay.n_tokens]
            dropped = torch.ones(lay.n_tokens, dtype=torch.bool, device=device)
            dropped[keep.to(device)] = False
            drop[item_where[dropped, 0], item_where[dropped, 1]] = True
            keep_rows.append(keep)
            sels.append(sel)
            offset += lay.n_tokens
            report.visual_tokens_before += lay.n_tokens
            report.visual_tokens_after += int(keep.numel())
        report.selections[mod] = sels
        mm_outputs[mod] = adapter.rebuild(enc, mod, keep_rows)
        kw.pop(_PIXEL_KEYS[mod], None)
    # forward() refuses raw pixels next to mm_encoder_outputs: encode the unpruned modality as is.
    for mod, key in _PIXEL_KEYS.items():
        if mod not in mods and kw.get(key) is not None and mm_outputs.get(mod) is None:
            mm_outputs[mod] = adapter.encode(model, kw, mod)
            kw.pop(key, None)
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


def _ragged_llava(kw: dict) -> bool:
    vid = (kw.get("mm_encoder_outputs") or {}).get("video")
    pooled = getattr(vid, "pooler_output", None)
    return isinstance(pooled, torch.Tensor) and pooled.dim() == 3 and pooled.shape[0] == 1


def wrap(
    model,
    retain_ratio: float = 0.3,
    config: PreViCConfig | None = None,
    *,
    images: str = "auto",
):
    """Make ``model.generate`` apply PreViC.  Returns the same model object.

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
            model, kwargs, float(ratio), model.previc_config, images=model.previc_images
        )
        model.previc_last_report = report
        expand = max(int(kwargs.get("num_beams", 1) or 1), int(kwargs.get("num_return_sequences", 1) or 1))
        gc = kwargs.get("generation_config") or getattr(model, "generation_config", None)
        if gc is not None:
            expand = max(expand, int(getattr(gc, "num_beams", 1) or 1), int(getattr(gc, "num_return_sequences", 1) or 1))
        if expand > 1 and orig_ids.shape[0] > 1 and _ragged_llava(new_kwargs):
            raise NotImplementedError(
                "PreViC: videos in this batch kept different token counts, which LLaVA-OneVision "
                "cannot expand for beam search / num_return_sequences. Use batch size 1 or "
                "PreViCConfig(budget_mode='exact')."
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
