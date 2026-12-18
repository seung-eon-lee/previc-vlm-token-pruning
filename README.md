# PreViC — training-free visual token pruning for video VLMs

**PreViC (Predictive Visual Compression)** prunes the visual tokens a video vision-language model
(VLM) sends to its language model, at any retention ratio you choose, with no training and no
change to model weights. It keeps the tokens that **cannot be predicted** from a few anchor frames
and drops the rest, so long videos fit into a much smaller prefill and KV cache.

It ships as:

| Use it from | What you get |
|---|---|
| **Hugging Face transformers** (experimental) | `previc.hf.wrap(model, retain_ratio=0.3)`, then `model.generate(...)` as usual (Qwen2-VL to Qwen4, LLaVA-OneVision, LLaVA-NeXT-Video, InternVL; more coming) |
| **Python** | `previc.select(features, retain_ratio)` on any `[frames, tokens, dim]` tensor (torch or numpy) |
| **C / C++** | dependency-free C99 library `libprevic` (`previc.h`, `previc.hpp`), OpenMP optional — for edge runtimes |
| **llama.cpp** | helper for `libmtmd` video embeddings (in progress) |

Keywords: visual token pruning, token compression, token merging alternative, video LLM
acceleration, efficient multimodal inference, KV-cache reduction, edge AI, Qwen2.5-VL, Qwen3-VL,
LLaVA-OneVision, InternVL, llama.cpp.

## Install

```bash
pip install "previc[hf] @ git+https://github.com/seung-eon-lee/previc-vlm-token-pruning"
# or, from a clone (builds the C core too)
uv pip install ".[hf]"
```

## Quick start

The repository ships a 22-second public-domain clip ([`assets/wild_horses.webm`](assets/), U.S. BLM
footage). `examples/quickstart.py` loads it, runs the model once unpruned and once per retain
ratio, and prints the token counts and answers:

```bash
git clone https://github.com/seung-eon-lee/previc-vlm-token-pruning && cd previc-vlm-token-pruning
uv pip install ".[hf]" av            # or: pip install ".[hf]" av
python examples/quickstart.py        # default: Qwen/Qwen2.5-VL-7B-Instruct, 16 frames, ratios 0.5 0.3 0.1
```

Output on one RTX A5000 (24 GB, bf16, greedy, 48 new tokens; `time` = full `generate` call
including PreViC):

```text
model : Qwen/Qwen2.5-VL-7B-Instruct
video : wild_horses.webm, 16 frames 640x360
PreViC: PreViCConfig(n_anchors=2, anchor_share=0.3, knn=4, min_keep_per_frame=4, budget_mode='paper', ridge_eps=0.001)

setting        visual tokens  prompt tokens  time (s)
unpruned                2392           2420      2.03
PreViC r=0.5            1196           1224      1.93
PreViC r=0.3             718            746      1.74
PreViC r=0.1             239            267      1.69

[unpruned] The video depicts a group of horses running across a vast, open landscape. The terrain is dry and sparsely vegetated with low-lying shrubs and grasses. As the horses move, they stir up dust, creating a trail
[PreViC r=0.5] The video depicts a group of horses running across a vast, open landscape. The terrain is dry and sparsely vegetated, with patches of low-lying shrubs scattered across the ground. The horses are moving at a fast pace,
[PreViC r=0.3] The video depicts a wide, open landscape with sparse vegetation and a few scattered bushes. In the distance, a group of wild horses is seen running across the terrain, kicking up dust as they move. The horses appear to be in motion,
[PreViC r=0.1] The video depicts a vast, arid landscape with sparse vegetation. In the foreground, there is a person riding a horse, moving across the terrain. The rider appears to be dressed in dark clothing and is holding a long object, possibly a
```

<details>
<summary>Same run with <code>--model Qwen/Qwen3-VL-8B-Instruct</code></summary>

```text
setting        visual tokens  prompt tokens  time (s)
unpruned                1760           1843      2.40
PreViC r=0.5             880            963      2.32
PreViC r=0.3             528            611      2.18
PreViC r=0.1             176            259      2.13

[unpruned] A herd of horses runs across a dry, brush-filled plain. They kick up dust as they gallop, moving from right to left across the frame. The camera pans to follow their movement. As they disappear from view, a lone rider
[PreViC r=0.5] A herd of horses runs across a dry, brush-filled plain. They kick up dust as they gallop, moving from right to left across the frame. The camera pans to follow their movement. As they disappear into the distance, a lone
[PreViC r=0.3] The video opens with a wide shot of a vast, arid landscape dotted with sparse vegetation. A group of horses can be seen running across the terrain, kicking up dust as they gallop. The camera follows their movement, panning to
[PreViC r=0.1] The video opens with a wide shot of a dry, arid landscape dotted with sparse green shrubs. A group of horses, some white and some dark, are seen running across the terrain, kicking up dust as they move. The camera
```
</details>

On a desktop GPU with a 2k-token prompt, decoding dominates the time; the prefill and KV-cache
savings grow with more frames, longer videos and slower (edge) devices. Every option of the script
is listed in the next section (`python examples/quickstart.py --help`).

### Options and hyper-parameters

| Name | Where | Default | Candidates / range | Notes |
|---|---|---|---|---|
| `--model` / `model_id` | `from_pretrained` | `Qwen/Qwen2.5-VL-7B-Instruct` | any id in [Supported models](#supported-models-hugging-face-experimental) | |
| `--video` | quickstart | `assets/wild_horses.webm` | any file PyAV can read | |
| `--frames` | quickstart | `16` | 8 to 64 | frames sampled before the model; the paper used 16 (short videos) and 32 (long videos) |
| `--ratios` / `retain_ratio` | `wrap`, `select` | `0.5 0.3 0.1` (quickstart), `0.3` (`wrap`) | 0.05 to 1.0; paper evaluated 0.1 to 0.8 | fraction of visual tokens kept; clamped to [0.05, 1]; `1.0` or `previc_ratio=None` disables pruning |
| `--n-anchors` / `n_anchors` (A) | `PreViCConfig` | `2` | 1, 2, 3, 4, 8, 16 tested | number of anchor frames; frame 0 is always one |
| `--anchor-share` / `anchor_share` (r) | `PreViCConfig` | `0.3` | 0.0 to 1.0 (0, 0.2, 0.3, 0.5, 0.7, 1.0 tested) | share of the budget spent on anchor tokens; accuracy is flat for r ≥ 0.2, r = 0 hurts |
| `--knn` / `knn` (k) | `PreViCConfig` | `4` | 1, 2, 4, 8, 16 tested | anchor tokens used to predict each token; 4 and 8 are best |
| `--min-keep-per-frame` | `PreViCConfig` | `4` | ≥ 0 | per-frame floor so no frame disappears |
| `ridge_eps` | `PreViCConfig` | `1e-3` | 0 to 1e-1 tested (no effect) | ridge λ = max(eps, eps·mean diag(BBᵀ)) |
| `--budget-mode` / `budget_mode` | `PreViCConfig` | `paper` | `paper`, `exact` | see [Budget modes](#budget-modes) |
| `images` | `wrap`, `prune_inputs` | `auto` | `auto`, `fallback`, `keep` | image inputs: `auto` prunes them only when the request has no video |
| `processor` | `wrap`, `prune_inputs` | `None` | the model's processor | needed only by InternVL (frames are marked in text) |
| `--max-new-tokens` | quickstart | `48` | | |

Sensitivity statements (A, r, k, λ) come from the paper's ablations on LLaVA-OneVision with
MVBench; the defaults reproduce the paper.

### In your own code

```python
from transformers import AutoModelForImageTextToText, AutoProcessor
import previc

model_id = "Qwen/Qwen2.5-VL-7B-Instruct"
model = AutoModelForImageTextToText.from_pretrained(model_id, dtype="auto", device_map="auto")
processor = AutoProcessor.from_pretrained(model_id)
model = previc.hf.wrap(model, retain_ratio=0.3)          # optional: config=previc.PreViCConfig(...)

# prompt: chat-template text with a video placeholder; frames: uint8 array [F, H, W, 3]
# (examples/quickstart.py shows both)
inputs = processor(text=[prompt], videos=[frames], return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=64)         # out keeps your original prompt ids
print(model.previc_last_report.visual_tokens_before, "->", model.previc_last_report.visual_tokens_after)
```

On raw visual features (any model, any runtime):

```python
import torch, previc

feats = torch.randn(16, 196, 896)              # [frames, tokens per frame, hidden], post-projector
sel = previc.select(feats, retain_ratio=0.3)    # which tokens to keep
kept = feats.reshape(-1, 896)[sel.indices]      # [K, 896], original order
print(sel.target_tokens, sel.realized_tokens, sel.kept_per_frame)
```

From C:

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

Requires `transformers>=5.18` (a family is usable only once your transformers version ships it; e.g. Qwen4 is missing from 5.20.2, the version pip resolves on Python 3.10 today). Every family below is tested with tiny random-weight models: the
pruned forward pass must equal the unpruned sequence with the dropped tokens masked out, and
`generate` (greedy, beam search, batches) must run end to end. On real checkpoints
(Qwen2.5-VL-7B-Instruct, Qwen3-VL-8B-Instruct, LLaVA-OneVision-0.5B-hf, LLaVA-NeXT-Video-7B-hf,
InternVL3-2B-hf; one 16-frame video, bf16):

* `retain_ratio=1.0` reproduces the unpruned greedy output token for token;
* for Qwen2.5-VL and Qwen3-VL the kept tokens are identical to the paper's research
  implementation on the same visual features;
* the pruned forward pass gives the same next-token argmax as the unpruned sequence with the
  dropped tokens masked out;
* at 0.5 / 0.3 / 0.1 the prompt shrinks from 1527 to 779 / 480 / 181 tokens (Qwen2.5-VL). Answers
  stay on topic at 0.5 and 0.3; at 0.1 small models can drift (InternVL3-2B gave an off-topic
  answer on a CLEVRER clip).

The paper's LLaVA-OneVision numbers were produced with the original LLaVA-NeXT code base; the
`-hf` port here uses the same selector but its accuracy has not been re-measured yet.

| Family | Example `model_id` | `model_type` | Positions after pruning | Checked on |
|---|---|---|---|---|
| Qwen2.5-VL | `Qwen/Qwen2.5-VL-7B-Instruct` (also 3B, 32B, 72B) | `qwen2_5_vl` | original 3-D M-RoPE ids | real checkpoint |
| Qwen3-VL | `Qwen/Qwen3-VL-8B-Instruct` (also 2B, 4B, 32B) | `qwen3_vl` | original M-RoPE ids; DeepStack features pruned alike | real checkpoint |
| LLaVA-OneVision | `llava-hf/llava-onevision-qwen2-0.5b-ov-hf` (also 7b) | `llava_onevision` | compact 1-D re-index | real checkpoint (0.5B) |
| Qwen2-VL | `Qwen/Qwen2-VL-7B-Instruct` | `qwen2_vl` | original 3-D M-RoPE ids | tiny model |
| Qwen3-VL-MoE | `Qwen/Qwen3-VL-30B-A3B-Instruct` | `qwen3_vl_moe` | original M-RoPE ids; DeepStack | tiny model |
| Qwen3.5 | `Qwen/Qwen3.5-27B` | `qwen3_5` | original M-RoPE ids (hybrid linear-attention LM) | tiny model |
| Qwen4 | Qwen4 checkpoints | `qwen4` | original M-RoPE ids (hybrid linear-attention LM) | tiny model |
| LLaVA-NeXT-Video | `llava-hf/LLaVA-NeXT-Video-7B-hf` | `llava_next_video` | compact 1-D re-index | real checkpoint (7B) |
| InternVL (HF format, `-hf` repos) | `OpenGVLab/InternVL3-2B-hf` (also 1B, 8B, 14B, 38B) | `internvl` | compact 1-D re-index | real checkpoint (2B) |

InternVL writes each video frame as an image (`FrameN: <img>...</img>`), so the frames can only
be found from the text: pass the processor, `previc.hf.wrap(model, processor=processor)`.
Multi-tile images take the spatial fallback under the same `images` policy as the Qwen family.
Beam search / `num_return_sequences` with batch size > 1 is not supported for InternVL after
pruning; batch size 1 works.

More families (SmolVLM2, GLM-4.1V, VideoLLaMA3) are being added.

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
