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

import re
import warnings
from dataclasses import dataclass, replace
from typing import Any

import torch


@dataclass
class ItemLayout:
    """Token layout of one visual item (a video, or an image for the spatial fallback)."""

    n_frames: int
    tokens_per_frame: int
    n_suffix: int = 0  # structural tokens after the F*T content tokens (always kept)
    kind: str = "video"  # "video" or "image" (reporting / pruning policy)
    prune: bool = True  # False: keep every token of this item

    @property
    def n_tokens(self) -> int:
        return self.n_frames * self.tokens_per_frame + self.n_suffix


@dataclass
class Group:
    """One ``mm_encoder_outputs`` entry: the encoder output and the items it holds, in
    placeholder order.  ``layouts is None`` means "encoded, passed through untouched"."""

    key: str  # key in mm_encoder_outputs ("video" / "image")
    pixel_key: str  # processor key consumed by this entry
    enc: Any
    token_id: int
    layouts: list[ItemLayout] | None = None
    rows: list[torch.Tensor] | None = None  # per item [n_tokens, D]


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

    # ---- grouping ----------------------------------------------------------------------------
    def groups(self, model, inputs: dict, images: str = "auto", processor=None) -> list[Group]:
        """Encode every visual input once and say which items PreViC may prune.

        Default: ``pixel_values_videos`` -> one "video" entry, every item pruned;
        ``pixel_values`` -> one "image" entry, pruned with the spatial fallback when the policy
        allows it (``auto``: only if the batch has no video) and the family supports it."""

        out: list[Group] = []
        has_video = inputs.get("pixel_values_videos") is not None
        has_image = inputs.get("pixel_values") is not None
        if has_image:
            enc = self.encode(model, inputs, "image")
            g = Group("image", "pixel_values", enc, self.token_id(model, "image"))
            want = images == "fallback" or (images == "auto" and not has_video)
            if want and self.supports_images:
                g.layouts = [replace(l, kind="image") for l in self.image_items(model, inputs, enc)]
                g.rows = self.item_rows(enc, "image")
            elif want:
                warnings.warn(
                    f"PreViC: image token pruning is not supported for {type(self).__name__}; "
                    "images are passed through unpruned",
                    stacklevel=4,
                )
            out.append(g)
        if has_video:
            enc = self.encode(model, inputs, "video")
            g = Group("video", "pixel_values_videos", enc, self.token_id(model, "video"))
            g.layouts = self.video_items(model, inputs, enc)
            g.rows = self.item_rows(enc, "video")
            out.append(g)
        return out

    # ---- positions ---------------------------------------------------------------------------
    def full_positions(self, model, inputs: dict) -> torch.Tensor | None:
        return None

    # ---- rebuild -----------------------------------------------------------------------------
    def rebuild_group(self, group: "Group", keep_rows: list[torch.Tensor]):
        return self.rebuild(group.enc, group.key, keep_rows)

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
    """Qwen3.5 / Qwen4 (dense and MoE): Qwen3-VL-style timestamped frames, no DeepStack.  Their
    language models are hybrids with linear-attention (Gated DeltaNet) layers, and Qwen4-MoE adds
    per-layer n-gram embeddings with a convolution; for these, removing a token is not the same as
    masking it.  Pruning is exact *removal*, which is what PreViC means."""

    model_types = ("qwen3_5", "qwen3_5_moe", "qwen4", "qwen4_moe")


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
# InternVL (1-D RoPE): videos arrive as "FrameN: <img>...</img>" image spans


_FRAME_RE = re.compile(r"Frame\s*(\d+)\s*:")


class InternVLAdapter(Adapter):
    """InternVL (HF-native ``internvl``, e.g. ``OpenGVLab/InternVL3-*-hf``).

    The processor flattens video frames into images: every frame becomes one 448x448 tile written
    as ``FrameN: <img>`` + ``image_seq_length`` image tokens + ``</img>``, and everything shares
    ``pixel_values``.  Frames are recognised from that ``FrameN:`` text, so the processor (its
    tokenizer) must be given: ``previc.hf.wrap(model, processor=processor)``.  Images (possibly
    several tiles) take the spatial fallback under the ``images`` policy."""

    model_types = ("internvl",)
    position_kind = "1d"
    supports_images = True
    LOOKBACK = 12  # tokens before a span searched for "FrameN:"

    def groups(self, model, inputs, images="auto", processor=None):
        if inputs.get("pixel_values") is None:
            return []
        tok = getattr(processor, "tokenizer", processor)
        if tok is None or not hasattr(tok, "decode"):
            raise ValueError(
                "InternVL marks video frames only with 'FrameN:' text; pass the processor: "
                "previc.hf.wrap(model, processor=processor) / prune_inputs(..., processor=processor)"
            )
        tid = self.token_id(model, "image")
        seq = int(model.config.image_seq_length)
        enc = self.encode(model, inputs, "image")
        tiles = enc.pooler_output  # [n_tiles, seq, D]
        if tiles.dim() != 3 or tiles.shape[1] != seq:
            raise RuntimeError(f"unexpected InternVL features {tuple(tiles.shape)} (seq={seq})")
        ids = inputs["input_ids"]
        spans = []  # (row, start, length, frame_number or None)
        for b in range(ids.shape[0]):
            m = (ids[b] == tid).tolist()
            i, L = 0, len(m)
            while i < L:
                if not m[i]:
                    i += 1
                    continue
                j = i
                while j < L and m[j]:
                    j += 1
                prev_end = spans[-1][1] + spans[-1][2] if spans and spans[-1][0] == b else 0
                ctx = ids[b, max(prev_end, i - self.LOOKBACK) : i].tolist()
                hit = _FRAME_RE.findall(tok.decode(ctx)) if ctx else []
                spans.append((b, i, j - i, int(hit[-1]) if hit else None))
                i = j
        # group consecutive single-tile frame spans of one row into videos
        items, cur = [], None  # each item: dict(kind, spans)
        for sp in spans:
            b, _, length, frame_no = sp
            is_frame = frame_no is not None and length == seq
            if is_frame and cur is not None and cur["row"] == b and frame_no != 1 and frame_no == cur["last"] + 1:
                cur["spans"].append(sp)
                cur["last"] = frame_no
                continue
            cur = {"kind": "video" if is_frame else "image", "row": b, "spans": [sp], "last": frame_no or 0}
            items.append(cur)
        n_tiles_total = sum(sp[2] // seq for sp in spans)
        if n_tiles_total != tiles.shape[0]:
            raise RuntimeError(f"{n_tiles_total} tiles in the prompt vs {tiles.shape[0]} encoded")
        has_video = any(it["kind"] == "video" and len(it["spans"]) > 1 for it in items)
        layouts, rows, t0 = [], [], 0
        flat = tiles.reshape(-1, tiles.shape[-1])
        for it in items:
            n_tok = sum(sp[2] for sp in it["spans"])
            r = flat[t0 : t0 + n_tok]
            t0 += n_tok
            if it["kind"] == "video" and len(it["spans"]) > 1:
                layouts.append(ItemLayout(len(it["spans"]), seq, 0, kind="video"))
            else:
                prune_img = images == "fallback" or (images == "auto" and not has_video)
                layouts.append(ItemLayout(1, n_tok, 0, kind="image", prune=prune_img))
            rows.append(r)
        return [Group("image", "pixel_values", enc, tid, layouts, rows)]

    def rebuild_group(self, group, keep_rows):
        kept = [r.index_select(0, k.to(r.device)) for r, k in zip(group.rows, keep_rows)]
        # forward() masked-scatters pooler_output by element count: one pseudo-item is valid.
        return replace_output(group.enc, pooler_output=torch.cat(kept, dim=0).unsqueeze(0))


# ------------------------------------------------------------------------------------------------

_REGISTRY: dict[str, Adapter] = {}


def register(adapter: Adapter) -> Adapter:
    for mt in adapter.model_types:
        _REGISTRY[mt] = adapter
    return adapter


for _a in (
    QwenMRoPEAdapter(), Qwen3VLAdapter(), Qwen35Adapter(), LlavaOnevisionAdapter(), LlavaNextVideoAdapter(),
    InternVLAdapter(),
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
