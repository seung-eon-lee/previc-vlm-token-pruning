# PreViC — training-free visual token pruning for video VLMs

**PreViC (Predictive Visual Compression)** prunes the visual tokens a video vision-language model
(VLM) sends to its language model, at any retention ratio you choose, with no training and no
change to model weights. It keeps the tokens that **cannot be predicted** from a few anchor frames
and drops the rest, so long videos fit into a much smaller prefill and KV cache.

It ships as:

| Use it from | What you get |
|---|---|
| **Hugging Face transformers** (experimental) | `previc.hf.wrap(model, retain_ratio=0.3)`, then `model.generate(...)` as usual (Qwen2.5-VL, Qwen3-VL, LLaVA-OneVision, LLaVA-NeXT-Video; more coming) |
| **Python** | `previc.select(features, retain_ratio)` on any `[frames, tokens, dim]` tensor (torch or numpy) |
| **C / C++** | dependency-free C99 library `libprevic` (`previc.h`, `previc.hpp`), OpenMP optional — for edge runtimes |
| **llama.cpp** | helper for `libmtmd` video embeddings (in progress) |

Keywords: visual token pruning, token compression, token merging alternative, video LLM
acceleration, efficient multimodal inference, KV-cache reduction, edge AI, Qwen2.5-VL, Qwen3-VL,
LLaVA-OneVision, InternVL, llama.cpp.

## Install

```bash
pip install "previc[hf] @ git+https://github.com/seygodin/previc-vlm-token-pruning"
# or, from a clone (builds the C core too)
uv pip install ".[hf]"
```

## Quick start

### On visual features

```python
import torch, previc

feats = torch.randn(16, 196, 896)              # [frames, tokens per frame, hidden], post-projector
sel = previc.select(feats, retain_ratio=0.3)    # which tokens to keep
kept = feats.reshape(-1, 896)[sel.indices]      # [K, 896], original order
print(sel.target_tokens, sel.realized_tokens, sel.kept_per_frame)
```

### On a Hugging Face model

```python
from transformers import AutoModelForImageTextToText, AutoProcessor
import previc

model_id = "Qwen/Qwen2.5-VL-7B-Instruct"
model = AutoModelForImageTextToText.from_pretrained(model_id, dtype="auto", device_map="auto")
processor = AutoProcessor.from_pretrained(model_id)
model = previc.hf.wrap(model, retain_ratio=0.3)          # nothing else changes

inputs = processor.apply_chat_template(messages, add_generation_prompt=True,
                                       tokenize=True, return_dict=True, return_tensors="pt")
out = model.generate(**inputs.to(model.device), max_new_tokens=64)
```

### From C

```c
#include "previc.h"
previc_params p = previc_default_params();
p.retain_ratio = 0.3;
int32_t cap = previc_max_keep(F, T, &p);
int32_t *keep = malloc(cap * sizeof *keep);
previc_report rep;
int32_t k = previc_select(feats, F, T, D, D, &p, keep, cap, NULL, &rep);  // feats: float[F*T*D]
```

## How it works

For one video with `F` frames of `T` tokens:

1. **Anchors.** Frame 0 plus the most novel other frame (largest mean change to its predecessor)
   are anchor frames.
2. **Budget.** `K = round(F·T·ratio)` (at least 4 per frame). 30% of `K` is spent on anchor
   tokens; the rest goes to non-anchor tokens.
3. **Prediction residual.** Each non-anchor token is reconstructed by ridge regression from its
   k=4 most similar anchor tokens; tokens with the largest residual are new information and are
   kept.
4. **Floor.** Every frame keeps at least 4 tokens.

A single image (one frame) has no temporal context: PreViC is a video method, so images take a
simple **spatial fallback** (keep the tokens most different from the mean token). In the Hugging
Face integration this applies to Qwen-family image inputs when a request has no video
(`images="auto"`, default); LLaVA-family images (anyres tiling) are passed through unpruned.

### Budget modes

* `budget_mode="paper"` (default) reproduces the paper: the per-frame floor can add up to `4·F`
  tokens above the target, and at very high ratios the result can fall slightly short.
* `budget_mode="exact"` always returns exactly `target_count(F, T, ratio)` tokens, trimming or
  adding the tokens closest to the decision boundary. Use it when a runtime needs a fixed shape.

## Supported models (Hugging Face, experimental)

Requires `transformers>=5.18`. Every family below is tested with tiny random-weight models: the
pruned forward pass must equal the unpruned sequence with the dropped tokens masked out, and
`generate` (greedy, beam search, batches) must run end to end. On real checkpoints
(Qwen2.5-VL-7B-Instruct, Qwen3-VL-8B-Instruct, LLaVA-OneVision-0.5B-hf; one 16-frame video, bf16):

* `retain_ratio=1.0` reproduces the unpruned greedy output token for token;
* for Qwen2.5-VL and Qwen3-VL the kept tokens are identical to the paper's research
  implementation on the same visual features;
* at 0.5 / 0.3 / 0.1 the prompt shrinks from 1527 to 779 / 480 / 181 tokens (Qwen2.5-VL) and
  the answers stay on topic (see `examples/hf_video_generate.py`).

The paper's LLaVA-OneVision numbers were produced with the original LLaVA-NeXT code base; the
`-hf` port here uses the same selector but its accuracy has not been re-measured yet.

| Family | `model_type` | Positions after pruning |
|---|---|---|
| Qwen2-VL, Qwen2.5-VL | `qwen2_vl`, `qwen2_5_vl` | original 3-D M-RoPE ids of kept tokens |
| Qwen3-VL (dense, MoE) | `qwen3_vl`, `qwen3_vl_moe` | original M-RoPE ids; DeepStack features pruned alike |
| Qwen3.5, Qwen4 | `qwen3_5`, `qwen4` | original M-RoPE ids (hybrid linear-attention LMs) |
| LLaVA-OneVision | `llava_onevision` | compact 1-D re-index |
| LLaVA-NeXT-Video | `llava_next_video` | compact 1-D re-index |

Real checkpoints so far: Qwen2.5-VL, Qwen3-VL, LLaVA-OneVision (below); the other rows are tested
with tiny models only. More families (InternVL, SmolVLM2, GLM-4.1V, VideoLLaMA3) are being added.

## Citation

```bibtex
@inproceedings{lee2027previc,
  title     = {PreViC: Predictive Visual Compression for Video Vision-Language Models},
  author    = {Seungeon Lee and Sang-Chul Lee and Hwanjo Yu},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
