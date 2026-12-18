# SPDX-License-Identifier: Apache-2.0
"""Tiny random-weight models: PreViC through transformers must equal masking the dropped tokens.

For every family the pruned forward pass is compared with the UNPRUNED sequence in which the
dropped visual tokens are removed from attention (mask 0) while every surviving token keeps the
position it would have after pruning (native M-RoPE ids for Qwen, compact ids for 1-D models).
Causal attention makes the two mathematically identical, so the last-token logits must agree.
"""

from __future__ import annotations

import pytest
import torch

transformers = pytest.importorskip("transformers")

import previc  # noqa: E402
from previc import hf as phf  # noqa: E402
from previc.hf.adapters import get_adapter  # noqa: E402

TXT = dict(vocab_size=200, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
           num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096)
VS, VE, VID, IMG, TS = 150, 151, 152, 153, 154


def _qwen25():
    cfg = transformers.Qwen2_5_VLConfig(
        text_config=dict(TXT, rope_parameters={"rope_type": "default", "rope_theta": 10000.0,
                                               "mrope_section": [2, 3, 3]}),
        vision_config=dict(depth=2, hidden_size=32, intermediate_size=64, num_heads=2,
                           out_hidden_size=64, patch_size=14, spatial_merge_size=2,
                           temporal_patch_size=2, window_size=56, fullatt_block_indexes=[1],
                           tokens_per_second=2),
        image_token_id=IMG, video_token_id=VID, vision_start_token_id=VS, vision_end_token_id=VE,
    )
    return transformers.Qwen2_5_VLForConditionalGeneration(cfg)


def _qwen3():
    cfg = transformers.Qwen3VLConfig(
        text_config=dict(TXT, head_dim=16, rope_parameters={"rope_type": "default", "rope_theta": 10000.0,
                                                            "mrope_section": [4, 2, 2],
                                                            "mrope_interleaved": True}),
        vision_config=dict(depth=2, hidden_size=32, intermediate_size=64, num_heads=2,
                           out_hidden_size=64, patch_size=16, spatial_merge_size=2,
                           temporal_patch_size=2, num_position_embeddings=64,
                           deepstack_visual_indexes=[0, 1]),
        image_token_id=IMG, video_token_id=VID, vision_start_token_id=VS, vision_end_token_id=VE,
    )
    return transformers.Qwen3VLForConditionalGeneration(cfg)


def _llava_ov():
    cfg = transformers.LlavaOnevisionConfig(
        vision_config=dict(model_type="siglip_vision_model", hidden_size=32, intermediate_size=64,
                           num_hidden_layers=2, num_attention_heads=2, image_size=56, patch_size=7),
        text_config=dict(TXT, model_type="qwen2"),
        image_token_index=IMG, video_token_index=VID, vision_feature_layer=-1,
        vision_feature_select_strategy="full",
    )
    return transformers.LlavaOnevisionForConditionalGeneration(cfg)


def _llava_next_video():
    cfg = transformers.LlavaNextVideoConfig(
        vision_config=dict(model_type="clip_vision_model", hidden_size=32, intermediate_size=64,
                           num_hidden_layers=2, num_attention_heads=2, image_size=56, patch_size=7,
                           projection_dim=32),
        text_config=dict(TXT, model_type="llama"),
        image_token_index=IMG, video_token_index=VID, vision_feature_layer=-1,
    )
    return transformers.LlavaNextVideoForConditionalGeneration(cfg)


def _text(n, g):
    return torch.randint(1, 100, (n,), generator=g).tolist()


def _qwen_video_tokens(family, t, hw):
    if family in TIMESTAMPED:  # Qwen3-VL and later: one timestamp + span per temporal cell
        ids = []
        for _ in range(t):
            ids += [TS, VS] + [VID] * hw + [VE]
        return ids
    return [VS] + [VID] * (t * hw) + [VE]


def _batch(rows: list[list[int]], extra: dict):
    L = max(len(r) for r in rows)
    ids = torch.zeros(len(rows), L, dtype=torch.long)
    mask = torch.zeros(len(rows), L, dtype=torch.long)
    for i, r in enumerate(rows):
        ids[i, L - len(r):] = torch.tensor(r)
        mask[i, L - len(r):] = 1
    out = {"input_ids": ids, "attention_mask": mask}
    out.update(extra)
    return out


def make_inputs(family: str, n_videos: int = 1, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    rows, extra = [], {}
    if family in QWEN_LIKE:
        t, h, w = 4, 8, 8
        patch = PATCH.get(family, 16)
        hw = h * w // 4
        for i in range(n_videos):
            rows.append(_text(5 + 3 * i, g) + _qwen_video_tokens(family, t, hw) + _text(4, g))
        extra["pixel_values_videos"] = torch.randn(n_videos * t * h * w, 3 * 2 * patch * patch, generator=g)
        extra["video_grid_thw"] = torch.tensor([[t, h, w]] * n_videos)
        if family == "qwen2_5_vl":
            extra["second_per_grid_ts"] = torch.ones(n_videos)
        batch = _batch(rows, extra)
        batch["mm_token_type_ids"] = (batch["input_ids"] == VID).long() * 2
        return batch
    frames, per_frame = 4, 16
    n_tok = frames * per_frame + (1 if family == "llava_onevision" else 0)
    for i in range(n_videos):
        rows.append(_text(5 + 3 * i, g) + [VID] * n_tok + _text(4, g))
    extra["pixel_values_videos"] = torch.randn(n_videos, frames, 3, 56, 56, generator=g)
    return _batch(rows, extra)


def _qwen2():
    cfg = transformers.Qwen2VLConfig(
        text_config=dict(TXT, rope_parameters={"rope_type": "default", "rope_theta": 10000.0,
                                               "mrope_section": [2, 3, 3]}),
        vision_config=dict(depth=2, embed_dim=32, hidden_size=64, mlp_ratio=2, num_heads=2,
                           patch_size=14, spatial_merge_size=2, temporal_patch_size=2),
        image_token_id=IMG, video_token_id=VID, vision_start_token_id=VS, vision_end_token_id=VE,
    )
    return transformers.Qwen2VLForConditionalGeneration(cfg)


def _qwen3_moe():
    cfg = transformers.Qwen3VLMoeConfig(
        text_config=dict(TXT, head_dim=16, num_experts=4, num_experts_per_tok=2,
                         moe_intermediate_size=32, decoder_sparse_step=1,
                         rope_parameters={"rope_type": "default", "rope_theta": 10000.0,
                                          "mrope_section": [4, 2, 2], "mrope_interleaved": True}),
        vision_config=dict(depth=2, hidden_size=32, intermediate_size=64, num_heads=2,
                           out_hidden_size=64, patch_size=16, spatial_merge_size=2,
                           temporal_patch_size=2, num_position_embeddings=64,
                           deepstack_visual_indexes=[0, 1]),
        image_token_id=IMG, video_token_id=VID, vision_start_token_id=VS, vision_end_token_id=VE,
    )
    return transformers.Qwen3VLMoeForConditionalGeneration(cfg)


_HYBRID_TXT = dict(TXT, head_dim=32, linear_conv_kernel_dim=4, linear_key_head_dim=8,
                   linear_value_head_dim=8, linear_num_key_heads=2, linear_num_value_heads=4,
                   rope_parameters={"rope_type": "default", "rope_theta": 10000.0,
                                    "mrope_section": [3, 3, 2], "mrope_interleaved": True,
                                    "partial_rotary_factor": 0.5})
_QWEN35_VISION = dict(depth=2, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64,
                      patch_size=16, spatial_merge_size=2, temporal_patch_size=2,
                      num_position_embeddings=64)


def _qwen35(layer_types):
    cfg = transformers.Qwen3_5Config(
        text_config=dict(_HYBRID_TXT, layer_types=layer_types),
        vision_config=dict(_QWEN35_VISION),
        image_token_id=IMG, video_token_id=VID, vision_start_token_id=VS, vision_end_token_id=VE,
    )
    return transformers.Qwen3_5ForConditionalGeneration(cfg)


def _qwen4(layer_types):
    cfg = transformers.Qwen4Config(
        text_config=dict(_HYBRID_TXT, layer_types=layer_types, hc_count=2, hc_lowrank=8,
                         indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=16,
                         indexer_budget=2048, indexer_compress_ratio=4),
        vision_config=dict(_QWEN35_VISION),
        image_token_id=IMG, video_token_id=VID, vision_start_token_id=VS, vision_end_token_id=VE,
    )
    return transformers.Qwen4ForConditionalGeneration(cfg)


_MOE = dict(moe_intermediate_size=32, shared_expert_intermediate_size=32, num_experts=4, num_experts_per_tok=2)


def _qwen35_moe(layer_types):
    cfg = transformers.Qwen3_5MoeConfig(
        text_config=dict(_HYBRID_TXT, **_MOE, layer_types=layer_types),
        vision_config=dict(_QWEN35_VISION),
        image_token_id=IMG, video_token_id=VID, vision_start_token_id=VS, vision_end_token_id=VE,
    )
    return transformers.Qwen3_5MoeForConditionalGeneration(cfg)


def _qwen4_moe(layer_types, ple_layer_ids=None):
    ple = {} if not ple_layer_ids else dict(ple_layer_ids=ple_layer_ids, ple_embed_dim=32, heads_per_ngram=2,
                                            ngram_vocab_size_base=1000, split_ngram_parts=1, eos_token_id=199)
    cfg = transformers.Qwen4MoeConfig(
        text_config=dict(_HYBRID_TXT, **_MOE, layer_types=layer_types, hc_count=2, hc_lowrank=8,
                         indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=16,
                         indexer_budget=2048, indexer_compress_ratio=4, **ple),
        vision_config=dict(_QWEN35_VISION),
        image_token_id=IMG, video_token_id=VID, vision_start_token_id=VS, vision_end_token_id=VE,
    )
    return transformers.Qwen4MoeForConditionalGeneration(cfg)


FAMILIES = {
    "qwen2_vl": _qwen2,
    "qwen2_5_vl": _qwen25,
    "qwen3_vl": _qwen3,
    "qwen3_vl_moe": _qwen3_moe,
    # softmax-attention-only variants: removing a token == masking it, so the equivalence holds
    "qwen3_5": lambda: _qwen35(["full_attention", "full_attention"]),
    "qwen4": lambda: _qwen4(["indexed_attention", "indexed_attention"]),
    "qwen3_5_moe": lambda: _qwen35_moe(["full_attention", "full_attention"]),
    "qwen4_moe": lambda: _qwen4_moe(["indexed_attention", "indexed_attention"]),
    "llava_onevision": _llava_ov,
    "llava_next_video": _llava_next_video,
}
QWEN_LIKE = {"qwen2_vl", "qwen2_5_vl", "qwen3_vl", "qwen3_vl_moe", "qwen3_5", "qwen4", "qwen3_5_moe", "qwen4_moe"}
TIMESTAMPED = {"qwen3_vl", "qwen3_vl_moe", "qwen3_5", "qwen4", "qwen3_5_moe", "qwen4_moe"}
PATCH = {"qwen2_vl": 14, "qwen2_5_vl": 14}


# families newer than the installed transformers (e.g. Qwen4 on Python 3.10) are skipped
NEEDS = {"qwen3_5": "Qwen3_5Config", "qwen4": "Qwen4Config", "internvl": "InternVLConfig",
         "qwen3_5_moe": "Qwen3_5MoeConfig", "qwen4_moe": "Qwen4MoeConfig"}


def _require(family):
    name = NEEDS.get(family)
    if name is not None and not hasattr(transformers, name):
        pytest.skip(f"transformers {transformers.__version__} has no {name}")


@pytest.fixture(scope="module", params=sorted(FAMILIES))
def family_model(request):
    _require(request.param)
    torch.manual_seed(0)
    model = FAMILIES[request.param]().eval()
    return request.param, model


def _reference_logits(model, family, inputs, keep_mask):
    """Unpruned sequence, dropped tokens masked out, surviving tokens at their pruned positions."""

    adapter = get_adapter(model)
    if adapter.position_kind == "mrope":
        pos = adapter.full_positions(model, inputs)
    else:
        pos = (keep_mask.long().cumsum(-1) - 1).clamp(min=0)
    kw = dict(inputs)
    kw["attention_mask"] = keep_mask.long()
    kw["position_ids"] = pos
    return model(**kw).logits[:, -1]


@torch.no_grad()
def test_ratio_one_is_identity(family_model):
    family, model = family_model
    inputs = make_inputs(family)
    kw, rep = phf.prune_inputs(model, inputs, 1.0, for_generate=False)
    assert torch.equal(kw["input_ids"], inputs["input_ids"])
    assert rep.visual_tokens_after == rep.visual_tokens_before
    torch.testing.assert_close(model(**kw).logits, model(**inputs).logits, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("n_videos", [1, 2])
@pytest.mark.parametrize("mode", ["paper", "exact"])
@torch.no_grad()
def test_pruned_equals_masked(family_model, n_videos, mode):
    family, model = family_model
    inputs = make_inputs(family, n_videos=n_videos, seed=n_videos)
    cfg = previc.PreViCConfig(budget_mode=mode)
    kw, rep = phf.prune_inputs(model, inputs, 0.4, cfg, for_generate=False)
    assert rep.visual_tokens_after < rep.visual_tokens_before
    assert kw["input_ids"].shape[1] < inputs["input_ids"].shape[1]
    for sels in rep.selections.values():
        for s in sels:
            if mode == "exact":
                assert s.realized_tokens == s.target_tokens
    got = model(**kw).logits[:, -1]
    ref = _reference_logits(model, family, inputs, rep.keep_mask)
    torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-4)


@torch.no_grad()
def test_wrapped_generate(family_model):
    family, model = family_model
    inputs = make_inputs(family, n_videos=2, seed=5)
    phf.wrap(model, retain_ratio=0.4)
    try:
        out = model.generate(**inputs, max_new_tokens=3, do_sample=False)
        rep = model.previc_last_report
        L = inputs["input_ids"].shape[1]
        assert torch.equal(out[:, :L], inputs["input_ids"])
        assert out.shape[1] == L + 3
        ref = _reference_logits(model, family, inputs, rep.keep_mask)
        assert torch.equal(out[:, L], ref.argmax(-1))
        # disabled per call -> plain generate
        out_full = model.generate(**inputs, max_new_tokens=2, do_sample=False, previc_ratio=None)
        assert model.previc_last_report is None and out_full.shape[1] == L + 2
    finally:
        phf.unwrap(model)


@torch.no_grad()
def test_wrapped_beam_search(family_model):
    family, model = family_model
    inputs = make_inputs(family, n_videos=1, seed=7)
    phf.wrap(model, retain_ratio=0.3)
    try:
        out = model.generate(**inputs, max_new_tokens=3, do_sample=False, num_beams=2,
                             num_return_sequences=2)
        assert out.shape[0] == 2
        L = inputs["input_ids"].shape[1]
        assert torch.equal(out[:, :L], inputs["input_ids"].repeat(2, 1))
    finally:
        phf.unwrap(model)


def test_unsupported_family_raises():
    class Dummy:
        class config:  # noqa: N801
            model_type = "not_a_vlm"

    with pytest.raises(NotImplementedError):
        phf.wrap(Dummy())


# ---- Qwen-specific: image fallback, mixed image + video, batched beam search ------------------


def make_qwen_inputs(family: str, with_image: bool, with_video: bool, n_rows: int = 1, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    patch = PATCH.get(family, 16)
    rows, pv, pi, vg, ig = [], [], [], [], []
    for i in range(n_rows):
        row = _text(4 + 2 * i, g)
        if with_image:
            h, w = 8, 12
            row += [VS] + [IMG] * (h * w // 4) + [VE] + _text(2, g)
            pi.append(torch.randn(h * w, 3 * 2 * patch * patch, generator=g))
            ig.append([1, h, w])
        if with_video:
            t, h, w = 4, 8, 8
            row += _qwen_video_tokens(family, t, h * w // 4)
            pv.append(torch.randn(t * h * w, 3 * 2 * patch * patch, generator=g))
            vg.append([t, h, w])
        rows.append(row + _text(3, g))
    extra = {}
    if pv:
        extra["pixel_values_videos"] = torch.cat(pv)
        extra["video_grid_thw"] = torch.tensor(vg)
        if family == "qwen2_5_vl":
            extra["second_per_grid_ts"] = torch.ones(len(vg))
    if pi:
        extra["pixel_values"] = torch.cat(pi)
        extra["image_grid_thw"] = torch.tensor(ig)
    batch = _batch(rows, extra)
    ids = batch["input_ids"]
    batch["mm_token_type_ids"] = (ids == IMG).long() + 2 * (ids == VID).long()
    return batch


@pytest.fixture(scope="module", params=["qwen2_5_vl", "qwen3_vl", "qwen3_5"])
def qwen_model(request):
    torch.manual_seed(0)
    _require(request.param)
    return request.param, FAMILIES[request.param]().eval()


@torch.no_grad()
def test_qwen_image_only_uses_spatial_fallback(qwen_model):
    family, model = qwen_model
    inputs = make_qwen_inputs(family, with_image=True, with_video=False, n_rows=2, seed=11)
    kw, rep = phf.prune_inputs(model, inputs, 0.4, for_generate=False)
    assert "image" in rep.selections and "video" not in rep.selections
    assert all(s.path == "spatial_fallback" for s in rep.selections["image"])
    got = model(**kw).logits[:, -1]
    ref = _reference_logits(model, family, inputs, rep.keep_mask)
    torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-4)
    kw2, rep2 = phf.prune_inputs(model, inputs, 0.4, images="keep", for_generate=False)
    assert rep2.visual_tokens_after == rep2.visual_tokens_before == 0
    assert torch.equal(kw2["input_ids"], inputs["input_ids"])


@torch.no_grad()
def test_qwen_mixed_image_video_forward(qwen_model):
    family, model = qwen_model
    inputs = make_qwen_inputs(family, with_image=True, with_video=True, n_rows=2, seed=12)
    kw, rep = phf.prune_inputs(model, inputs, 0.4, for_generate=False)  # images="auto": keep images
    assert set(rep.selections) == {"video"}
    assert "pixel_values" not in kw and kw["mm_encoder_outputs"].get("image") is not None
    got = model(**kw).logits[:, -1]
    ref = _reference_logits(model, family, inputs, rep.keep_mask)
    torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-4)
    kw, rep = phf.prune_inputs(model, inputs, 0.4, images="fallback", for_generate=False)
    assert set(rep.selections) == {"image", "video"}
    got = model(**kw).logits[:, -1]
    ref = _reference_logits(model, family, inputs, rep.keep_mask)
    torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-4)


@torch.no_grad()
def test_qwen_batched_beam_search(qwen_model):
    family, model = qwen_model
    inputs = make_qwen_inputs(family, with_image=False, with_video=True, n_rows=2, seed=13)
    phf.wrap(model, retain_ratio=0.3)
    try:
        out = model.generate(**inputs, max_new_tokens=3, do_sample=False, num_beams=2)
        L = inputs["input_ids"].shape[1]
        assert out.shape[0] == 2 and torch.equal(out[:, :L], inputs["input_ids"])
        mixed = make_qwen_inputs(family, with_image=True, with_video=True, n_rows=2, seed=14)
        out = model.generate(**mixed, max_new_tokens=2, do_sample=False)
        assert out.shape[1] == mixed["input_ids"].shape[1] + 2
    finally:
        phf.unwrap(model)


# ---- hybrid linear-attention language models (Qwen3.5 / Qwen4 defaults) -----------------------


@pytest.mark.parametrize("family", ["qwen3_5", "qwen4", "qwen3_5_moe", "qwen4_moe"])
@torch.no_grad()
def test_hybrid_linear_attention_generate(family):
    _require(family)
    torch.manual_seed(0)
    if family == "qwen3_5":
        model = _qwen35(["linear_attention", "full_attention"]).eval()
    elif family == "qwen4":
        model = _qwen4(["linear_attention", "indexed_attention"]).eval()
    elif family == "qwen3_5_moe":
        model = _qwen35_moe(["linear_attention", "full_attention"]).eval()
    else:  # as in Qwen4-35B-A3B: linear attention + per-layer n-gram embeddings (PLE) on a linear layer
        model = _qwen4_moe(["linear_attention", "indexed_attention"], ple_layer_ids=[1]).eval()
    inputs = make_inputs(family, n_videos=2, seed=21)
    kw, rep = phf.prune_inputs(model, inputs, 1.0, for_generate=False)
    torch.testing.assert_close(model(**kw).logits, model(**inputs).logits, rtol=1e-4, atol=1e-4)
    phf.wrap(model, retain_ratio=0.3)
    try:
        out = model.generate(**inputs, max_new_tokens=3, min_new_tokens=3, do_sample=False)
        L = inputs["input_ids"].shape[1]
        assert torch.equal(out[:, :L], inputs["input_ids"]) and out.shape[1] == L + 3
        assert model.previc_last_report.visual_tokens_after < model.previc_last_report.visual_tokens_before
    finally:
        phf.unwrap(model)


# ---- InternVL: frames are "FrameN: <img>...</img>" image spans --------------------------------

IV_START, IV_END, FR, COLON, NL = 155, 156, 160, 170, 171
IV_SEQ = 16


class FakeTokenizer:
    """Just enough of a tokenizer for the adapter's "FrameN:" detection."""

    names = {IV_START: "<img>", IV_END: "</img>", FR: "Frame", COLON: ":", NL: "\n",
             **{FR + d: str(d) for d in range(1, 10)}}

    def decode(self, ids):
        return "".join(self.names.get(int(i), " w") for i in ids)


class FakeProcessor:
    tokenizer = FakeTokenizer()


def _internvl():
    cfg = transformers.InternVLConfig(
        vision_config=dict(hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64,
                           image_size=[56, 56], patch_size=[7, 7]),
        text_config=dict(TXT, model_type="qwen2"),
        image_token_id=IMG, image_seq_length=IV_SEQ, downsample_ratio=0.5,
    )
    return transformers.InternVLForConditionalGeneration(cfg)


def make_internvl_inputs(rows_spec, seed=0):
    """rows_spec: per row, a list of ("video", n_frames) / ("image", n_tiles)."""

    g = torch.Generator().manual_seed(seed)
    rows, n_tiles = [], 0
    for spec in rows_spec:
        row = _text(4, g)
        for kind, n in spec:
            if kind == "video":
                for i in range(1, n + 1):
                    row += ([NL] if i > 1 else []) + [FR, FR + i, COLON, IV_START] + [IMG] * IV_SEQ + [IV_END]
                n_tiles += n
            else:
                row += [IV_START] + [IMG] * (IV_SEQ * n) + [IV_END]
                n_tiles += n
            row += _text(2, g)
        rows.append(row + _text(3, g))
    return _batch(rows, {"pixel_values": torch.randn(n_tiles, 3, 56, 56, generator=g)})


@pytest.fixture(scope="module")
def internvl_model():
    _require("internvl")
    torch.manual_seed(0)
    return _internvl().eval()


@pytest.mark.parametrize("spec,expect", [
    ([[("video", 6)], [("video", 5)]], {"video"}),
    ([[("image", 3)], [("image", 1), ("image", 2)]], {"image"}),
    ([[("video", 6), ("image", 2)], [("image", 1), ("video", 4)]], {"video"}),
])
@torch.no_grad()
def test_internvl_pruned_equals_masked(internvl_model, spec, expect):
    model = internvl_model
    inputs = make_internvl_inputs(spec, seed=len(str(spec)))
    kw, rep = phf.prune_inputs(model, inputs, 0.4, for_generate=False, processor=FakeProcessor())
    assert set(rep.selections) == expect
    if "video" in expect:
        assert all(s.path == "previc" for s in rep.selections["video"])
    got = model(**kw).logits[:, -1]
    ref = _reference_logits(model, "internvl", inputs, rep.keep_mask)
    torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-4)


@torch.no_grad()
def test_internvl_generate_and_processor_required(internvl_model):
    model = internvl_model
    inputs = make_internvl_inputs([[("video", 6)], [("video", 4), ("image", 2)]], seed=3)
    with pytest.raises(ValueError, match="processor"):
        phf.prune_inputs(model, inputs, 0.4)
    phf.wrap(model, retain_ratio=0.3, processor=FakeProcessor())
    try:
        out = model.generate(**inputs, max_new_tokens=3, do_sample=False)
        L = inputs["input_ids"].shape[1]
        assert torch.equal(out[:, :L], inputs["input_ids"])
        ref = _reference_logits(model, "internvl", inputs, model.previc_last_report.keep_mask)
        assert torch.equal(out[:, L], ref.argmax(-1))
        one = make_internvl_inputs([[("video", 5)]], seed=4)
        out = model.generate(**one, max_new_tokens=2, do_sample=False, num_beams=2)
        assert out.shape[1] == one["input_ids"].shape[1] + 2
    finally:
        phf.unwrap(model)


@pytest.mark.parametrize("family", ["qwen2_vl", "qwen2_5_vl", "qwen3_vl", "qwen3_vl_moe"])
def test_chunk_vision_same_features_and_generate(family):
    """Encoding one temporal unit at a time is the same computation (fp32) and works under PreViC."""

    torch.manual_seed(0)
    model = FAMILIES[family]().eval()
    inputs = make_inputs(family, n_videos=2)
    vis = model.model.visual
    with torch.no_grad():
        ref = vis(inputs["pixel_values_videos"], grid_thw=inputs["video_grid_thw"])
        phf.chunk_vision(model, 1)
        got = vis(inputs["pixel_values_videos"], grid_thw=inputs["video_grid_thw"])
    torch.testing.assert_close(got.pooler_output, ref.pooler_output, atol=1e-5, rtol=1e-4)
    if getattr(ref, "deepstack_features", None) is not None:
        for a, b in zip(got.deepstack_features, ref.deepstack_features):
            torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-4)
    phf.wrap(model, retain_ratio=0.5)
    out = model.generate(**inputs, max_new_tokens=3, do_sample=False)
    assert out.shape[1] == inputs["input_ids"].shape[1] + 3
    phf.unchunk_vision(model)
    assert not hasattr(vis, "_previc_full_forward")
    phf.unwrap(model)


def test_chunk_vision_unsupported_family():
    torch.manual_seed(0)
    model = FAMILIES["llava_onevision"]().eval()
    with pytest.raises(NotImplementedError):
        phf.chunk_vision(model, 1)

