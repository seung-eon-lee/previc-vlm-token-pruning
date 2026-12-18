# Copyright 2026 Seungeon Lee
# SPDX-License-Identifier: Apache-2.0
"""Per-family adapters: where the visual tokens of each video live and how positions work.

An adapter answers four questions for one batch of processor outputs:

1. ``encode``: run the model's own vision encoder (``get_video_features`` / ``get_image_features``).
2. ``video_items`` / ``image_items``: for every visual item, in placeholder order, its ``[F, T]``
   layout and how many trailing structural tokens (e.g. LLaVA-OneVision's newline) it carries.
3. ``full_positions``: the native position ids of the UNPRUNED sequence (M-RoPE models) or
   ``None`` for 1-D RoPE models, which are simply re-indexed after pruning.
4. ``rebuild``: a ``mm_encoder_outputs`` entry holding only the kept rows (and the same rows of
   any auxiliary per-token features such as Qwen3-VL DeepStack levels).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import torch


@dataclass
class ItemLayout:
    """Token layout of one visual item (a video, or an image for the spatial fallback)."""

    n_frames: int
    tokens_per_frame: int
    n_suffix: int = 0  # structural tokens after the F*T content tokens (always kept)

    @property
    def n_tokens(self) -> int:
        return self.n_frames * self.tokens_per_frame + self.n_suffix


class Adapter:
    """Base adapter. Subclasses set ``model_types`` and override the layout hooks."""

    model_types: tuple[str, ...] = ()
    position_kind: str = "1d"  # "1d" (compact re-index) or "mrope" (keep native 3-D positions)
    supports_images: bool = False

    # ---- encoding ---------------------------------------------------------------------------
    def base_model(self, model):
        return model.model if hasattr(model, "model") else model

    def encode(self, model, inputs: dict, modality: str):
        base = self.base_model(model)
        fn = getattr(base, f"get_{modality}_features")
        import inspect

        params = inspect.signature(fn).parameters
        kwargs = {k: inputs[k] for k in params if k != "kwargs" and k in inputs}
        kwargs["return_dict"] = True
        return fn(**kwargs)

    def pixel_key(self, modality: str) -> str:
        return "pixel_values_videos" if modality == "video" else "pixel_values"

    def token_id(self, model, modality: str) -> int:
        cfg = model.config
        name = "video_token_id" if modality == "video" else "image_token_id"
        value = getattr(cfg, name, None)
        if value is None and modality == "video":
            value = getattr(cfg, "video_token_index", None)
        if value is None and modality == "image":
            value = getattr(cfg, "image_token_index", None)
        if value is None:
            raise ValueError(f"{type(model).__name__} config has no {name}")
        return int(value)

    # ---- layout ------------------------------------------------------------------------------
    def item_rows(self, enc, modality: str) -> list[torch.Tensor]:
        """Per-item post-projector rows ``[n_tokens, D]`` in placeholder order."""

        pooled = enc.pooler_output
        if isinstance(pooled, (list, tuple)):
            return list(pooled)
        if pooled.dim() == 3:
            return list(pooled.unbind(0))
        return [pooled]

    def video_items(self, model, inputs: dict, enc) -> list[ItemLayout]:
        raise NotImplementedError

    def image_items(self, model, inputs: dict, enc) -> list[ItemLayout] | None:
        """Layouts for image-only spatial fallback (one frame each), or None if unsupported."""

        if not self.supports_images:
            return None
        return [ItemLayout(1, int(r.shape[0]), 0) for r in self.item_rows(enc, "image")]

    # ---- positions ---------------------------------------------------------------------------
    def full_positions(self, model, inputs: dict) -> torch.Tensor | None:
        return None

    # ---- rebuild -----------------------------------------------------------------------------
    def rebuild(self, enc, modality: str, keep_rows: list[torch.Tensor]):
        """Return a copy of ``enc`` whose per-item rows are restricted to ``keep_rows``."""

        rows = self.item_rows(enc, modality)
        new_rows = tuple(r.index_select(0, k.to(r.device)) for r, k in zip(rows, keep_rows))
        return replace_output(enc, pooler_output=new_rows)


def replace_output(enc, **fields):
    """Shallow-copy a ``ModelOutput`` with some fields replaced."""

    out = enc.__class__(**{k: v for k, v in enc.items()})
    for k, v in fields.items():
        setattr(out, k, v)
        out[k] = v
    return out


# ------------------------------------------------------------------------------------------------
# Qwen M-RoPE family


class QwenMRoPEAdapter(Adapter):
    """Qwen2-VL / Qwen2.5-VL: one placeholder span per video, ``grid_t`` temporal cells of
    ``(h/m)*(w/m)`` merged tokens.  A PreViC "frame" is one temporal cell (two input frames)."""

    model_types = ("qwen2_vl", "qwen2_5_vl")
    position_kind = "mrope"
    supports_images = True

    def merge_size(self, model) -> int:
        base = self.base_model(model)
        visual = getattr(base, "visual", None)
        if visual is not None and hasattr(visual, "spatial_merge_size"):
            return int(visual.spatial_merge_size)
        return int(model.config.vision_config.spatial_merge_size)

    def video_items(self, model, inputs, enc):
        m = self.merge_size(model)
        out = []
        for t, h, w in inputs["video_grid_thw"].tolist():
            out.append(ItemLayout(int(t), int(h * w // (m * m)), 0))
        return out

    def full_positions(self, model, inputs):
        base = self.base_model(model)
        import inspect

        fn = base.get_rope_index
        params = inspect.signature(fn).parameters
        kwargs = {
            k: inputs.get(k)
            for k in (
                "mm_token_type_ids",
                "image_grid_thw",
                "video_grid_thw",
                "second_per_grid_ts",
                "attention_mask",
            )
            if k in params
        }
        if "mm_token_type_ids" in params and kwargs.get("mm_token_type_ids") is None:
            raise ValueError(
                "mm_token_type_ids missing: pass the full processor output (return_mm_token_type_ids)"
            )
        positions, _ = fn(inputs["input_ids"], **kwargs)
        return positions  # [3, B, L]


class Qwen3VLAdapter(QwenMRoPEAdapter):
    """Qwen3-VL (dense and MoE): frames are separated by timestamp text, and DeepStack features
    carry one auxiliary row per visual token that must be pruned with the same indices."""

    model_types = ("qwen3_vl", "qwen3_vl_moe")

    def rebuild(self, enc, modality, keep_rows):
        rows = self.item_rows(enc, modality)
        new_rows = tuple(r.index_select(0, k.to(r.device)) for r, k in zip(rows, keep_rows))
        fields: dict[str, Any] = {"pooler_output": new_rows}
        deep = getattr(enc, "deepstack_features", None)
        if deep is not None:
            fields["deepstack_features"] = [
                tuple(level[i].index_select(0, keep_rows[i].to(level[i].device)) for i in range(len(rows)))
                for level in deep
            ]
        return replace_output(enc, **fields)


class Qwen35Adapter(QwenMRoPEAdapter):
    """Qwen3.5 / Qwen4: Qwen3-VL-style timestamped frames, no DeepStack.  Their language models
    are hybrids with linear-attention (Gated DeltaNet) layers, for which removing a token is not
    the same as masking it: pruning is still exact *removal*, which is what PreViC means."""

    model_types = ("qwen3_5", "qwen4")


# ------------------------------------------------------------------------------------------------
# LLaVA-OneVision family (1-D RoPE)


class LlavaOnevisionAdapter(Adapter):
    """LLaVA-OneVision: each video is ``F x 196`` pooled tokens followed by ONE learned newline.

    Video features come back as ``[n_videos, F*T + 1, D]``; the newline is kept and stays last.
    Positions are re-indexed compactly after pruning (the model uses 1-D RoPE).  Anyres images
    have a non-constant tokens-per-row layout and are passed through unchanged.
    """

    model_types = ("llava_onevision",)
    position_kind = "1d"
    supports_images = False

    def video_items(self, model, inputs, enc):
        pv = inputs["pixel_values_videos"]
        n_frames = int(pv.shape[1])
        out = []
        for rows in self.item_rows(enc, "video"):
            content = int(rows.shape[0]) - 1
            if content % n_frames:
                raise ValueError("unexpected LLaVA-OneVision video feature length")
            out.append(ItemLayout(n_frames, content // n_frames, 1))
        return out

    def rebuild(self, enc, modality, keep_rows):
        rows = self.item_rows(enc, modality)
        kept = [r.index_select(0, k.to(r.device)) for r, k in zip(rows, keep_rows)]
        # forward() calls `pooler_output.flatten(0, 1)`: it needs a 3-D tensor.  Equal-length items
        # stack as [n_items, K, D] (what generate() expects for beam/num_return_sequences
        # expansion); otherwise all rows go into one pseudo-item [1, sum K, D].
        if len({int(k.shape[0]) for k in kept}) == 1:
            return replace_output(enc, pooler_output=torch.stack(kept, dim=0))
        return replace_output(enc, pooler_output=torch.cat(kept, dim=0).unsqueeze(0))


class LlavaNextVideoAdapter(LlavaOnevisionAdapter):
    """LLaVA-NeXT-Video: ``F x (pooled grid)`` tokens per video, no newline.

    Its forward flattens each item separately, so a tuple of per-video rows is valid."""

    model_types = ("llava_next_video",)

    rebuild = Adapter.rebuild

    def video_items(self, model, inputs, enc):
        pv = inputs["pixel_values_videos"]
        n_frames = int(pv.shape[1])
        out = []
        for rows in self.item_rows(enc, "video"):
            n = int(rows.shape[0])
            if n % n_frames:
                raise ValueError("unexpected LLaVA-NeXT-Video feature length")
            out.append(ItemLayout(n_frames, n // n_frames, 0))
        return out


# ------------------------------------------------------------------------------------------------

_REGISTRY: dict[str, Adapter] = {}


def register(adapter: Adapter) -> Adapter:
    for mt in adapter.model_types:
        _REGISTRY[mt] = adapter
    return adapter


for _a in (
    QwenMRoPEAdapter(), Qwen3VLAdapter(), Qwen35Adapter(), LlavaOnevisionAdapter(), LlavaNextVideoAdapter()
):
    register(_a)


def get_adapter(model) -> Adapter:
    mt = getattr(model.config, "model_type", None)
    if mt not in _REGISTRY:
        raise NotImplementedError(
            f"PreViC has no adapter for model_type={mt!r}. Supported: {sorted(_REGISTRY)}"
        )
    return _REGISTRY[mt]


def supported_model_types() -> list[str]:
    return sorted(_REGISTRY)
