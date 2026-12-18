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

Output on one RTX A5000 (24 GB, bf16, greedy, 48 new tokens). `TTFT` is the time to the first
generated token and `time` the whole `generate` call; both include PreViC's own work (vision
encoding and token selection) and are medians of 3 runs. `peak mem` is the most memory PyTorch
allocated on the GPU during one call, model weights included; `KV cache` is the size of the cache
`generate` returns (prompt plus 48 new tokens). Every `change` column is against the unpruned run:

```text
model : Qwen/Qwen2.5-VL-7B-Instruct
video : wild_horses.webm, 16 frames 640x360
PreViC: PreViCConfig(n_anchors=2, anchor_share=0.3, knn=4, min_keep_per_frame=4, budget_mode='paper', ridge_eps=0.001)
GPU   : NVIDIA RTX A5000, weights 16.63 GB

setting        visual tokens  prompt tokens  TTFT (s)  change  time (s)  change  peak mem (GB)          change  KV cache (GB)           change
unpruned                2392           2420     0.834       -      2.03       -          17.19               -          0.141                -
PreViC r=0.5            1196           1224     0.646  -22.6%      1.84   -9.3%          17.09  -0.10 GB -0.6%          0.073 -0.069 GB -48.5%
PreViC r=0.3             718            746     0.559  -33.0%      1.77  -13.2%          17.09  -0.10 GB -0.6%          0.045 -0.096 GB -67.9%
PreViC r=0.1             239            267     0.501  -39.9%      1.70  -16.3%          17.09  -0.10 GB -0.6%          0.018 -0.123 GB -87.3%
(median time of 3 runs, highest peak memory; 48 new tokens, greedy; changes are against the unpruned run)

[unpruned] The video depicts a group of horses running across a vast, open landscape. The terrain is dry and sparsely vegetated with low-lying shrubs and grasses. As the horses move, they stir up dust, creating a trail
[PreViC r=0.5] The video depicts a group of horses running across a vast, open landscape. The terrain is dry and sparsely vegetated, with patches of low-lying shrubs scattered across the ground. The horses are moving at a fast pace,
[PreViC r=0.3] The video depicts a wide, open landscape with sparse vegetation and a few scattered bushes. In the distance, a group of wild horses is seen running across the terrain, kicking up dust as they move. The horses appear to be in motion,
[PreViC r=0.1] The video depicts a vast, arid landscape with sparse vegetation. In the foreground, there is a person riding a horse, moving across the terrain. The rider appears to be dressed in dark clothing and is holding a long object, possibly a
```

<details>
<summary>Same run with <code>--model Qwen/Qwen3-VL-8B-Instruct</code></summary>

```text
setting        visual tokens  prompt tokens  TTFT (s)  change  time (s)  change  peak mem (GB)          change  KV cache (GB)           change
unpruned                1760           1843     0.507       -      2.43       -          18.20               -          0.279                -
PreViC r=0.5             880            963     0.341  -32.8%      2.27   -6.8%          17.97  -0.23 GB -1.3%          0.149 -0.130 GB -46.6%
PreViC r=0.3             528            611     0.286  -43.5%      2.21   -9.1%          17.97  -0.23 GB -1.3%          0.097 -0.182 GB -65.2%
PreViC r=0.1             176            259     0.240  -52.7%      2.17  -10.9%          17.97  -0.23 GB -1.3%          0.045 -0.234 GB -83.8%
(median time of 3 runs, highest peak memory; 48 new tokens, greedy; changes are against the unpruned run)

[unpruned] A herd of horses runs across a dry, brush-filled plain. They kick up dust as they gallop, moving from right to left across the frame. The camera pans to follow their movement. As they disappear from view, a lone rider
[PreViC r=0.5] A herd of horses runs across a dry, brush-filled plain. They kick up dust as they gallop, moving from right to left across the frame. The camera pans to follow their movement. As they disappear into the distance, a lone
[PreViC r=0.3] The video opens with a wide shot of a vast, arid landscape dotted with sparse vegetation. A group of horses can be seen running across the terrain, kicking up dust as they gallop. The camera follows their movement, panning to
[PreViC r=0.1] The video opens with a wide shot of a dry, arid landscape dotted with sparse green shrubs. A group of horses, some white and some dark, are seen running across the terrain, kicking up dust as they move. The camera
```
</details>

Pruning shortens the prefill, so TTFT drops by 23 / 33 / 40 % (Qwen2.5-VL-7B) and 33 / 44 / 53 %
(Qwen3-VL-8B) at r = 0.5 / 0.3 / 0.1. The vision encoder still sees every frame, so that part of
TTFT stays. With a 2k-token prompt on a desktop GPU, decoding dominates the total time; prefill and
KV-cache savings grow with more frames, longer videos and slower (edge) devices. Every option of
the script is listed in the next section (`python examples/quickstart.py --help`).

#### Memory by stage

`examples/memory_profile.py` hooks every attention, MLP and norm module and charges each stretch of
one `generate` call to its stage. Peak memory per stage in GB above the weights and inputs, with
the change against the unpruned call (16 frames, RTX A5000, bf16, 48 new tokens):

| Model | Stage | unpruned | r=0.5 | r=0.3 | r=0.1 |
|---|---|---:|---:|---:|---:|
| Qwen2.5-VL-7B | vision encoder | 0.448 | 0.448 (-0.000, -0%) | 0.448 (-0.000, -0%) | 0.448 (-0.000, -0%) |
|  | PreViC selection + merge | 0.172 | 0.157 (-0.015, -9%) | 0.157 (-0.015, -9%) | 0.157 (-0.015, -9%) |
|  | LLM prefill | 0.549 | 0.289 (-0.260, -47%) | 0.185 (-0.365, -66%) | 0.082 (-0.467, -85%) |
|  | decode | 0.189 | 0.111 (-0.077, -41%) | 0.079 (-0.110, -58%) | 0.048 (-0.141, -75%) |
|  | **whole call (peak)** | 0.549 | 0.448 (-0.102, -19%) | 0.448 (-0.102, -19%) | 0.448 (-0.102, -19%) |
| | KV cache (end of call) | 0.141 | 0.073 (-0.069, -48%) | 0.045 (-0.096, -68%) | 0.018 (-0.123, -87%) |
| Qwen3-VL-8B | vision encoder | 0.378 | 0.378 (-0.000, -0%) | 0.378 (-0.000, -0%) | 0.378 (-0.000, -0%) |
|  | PreViC selection + merge | 0.187 | 0.178 (-0.009, -5%) | 0.178 (-0.009, -5%) | 0.178 (-0.009, -5%) |
|  | LLM prefill | 0.606 | 0.323 (-0.283, -47%) | 0.211 (-0.395, -65%) | 0.095 (-0.511, -84%) |
|  | decode | 0.359 | 0.200 (-0.160, -44%) | 0.133 (-0.226, -63%) | 0.069 (-0.290, -81%) |
|  | **whole call (peak)** | 0.606 | 0.378 (-0.229, -38%) | 0.378 (-0.228, -38%) | 0.378 (-0.229, -38%) |
| | KV cache (end of call) | 0.279 | 0.149 (-0.130, -47%) | 0.097 (-0.182, -65%) | 0.045 (-0.234, -84%) |

* **Prefill and decode shrink with the kept tokens.** Prefill memory is the KV cache built so far
  plus each layer's MLP activations for the whole prompt, so it drops by 47 / 66 / 85 %
  (Qwen2.5-VL); decode is mostly the KV cache, which drops by 48 / 68 / 87 %. The stage peaks fall a
  little less than the token count because about 0.02-0.03 GB in each does not depend on it.
* **The vision encoder does not.** PreViC selects from the encoder's output, so the encoder still
  sees every frame (Qwen2.5-VL: 9,568 patches before the 2x2 merge). Once prefill is smaller, the
  encoder sets the peak of the whole call, which is why the call peak falls by only 19 % / 38 %.
* **PreViC's own selection step** stays below the unpruned merge step: it scores tokens in
  blocks, so its temporary memory is bounded (the kept tokens are identical to scoring all at
  once, checked against the research implementation on real checkpoints).

#### Getting the saving into the peak: encode the video in chunks

The vision encoders of Qwen2-VL, Qwen2.5-VL and Qwen3-VL attend only within one temporal unit (two
frames), so the video can be encoded one unit at a time: `previc.hf.chunk_vision(model, units=1)`
(or `--vision-chunk 1` in the two example scripts). This is independent of PreViC and applies to
the unpruned baseline too. The encoder's peak falls to about a quarter (Qwen2.5-VL, 16 frames:
0.448 to 0.115 GB; it still grows with the frames because the features of every frame are kept),
and the peak of the call follows the language model, which PreViC shrinks. Peak of the whole call
(GB above weights and inputs, change against unpruned with the same encoding):

| Model | Frames | Vision encoding | unpruned | r=0.5 | r=0.3 | r=0.1 |
|---|---:|---|---:|---:|---:|---:|
| Qwen2.5-VL-7B | 16 | all at once | 0.549 | 0.448 (-0.102, -19%) | 0.448 (-0.102, -19%) | 0.448 (-0.102, -19%) |
| Qwen2.5-VL-7B | 16 | 1 unit per call | 0.545 | 0.291 (-0.254, -47%) | 0.184 (-0.361, -66%) | 0.157 (-0.389, -71%) |
| Qwen2.5-VL-7B | 32 | all at once | 1.083 | 0.894 (-0.189, -17%) | 0.894 (-0.189, -17%) | 0.894 (-0.189, -17%) |
| Qwen2.5-VL-7B | 32 | 1 unit per call | 1.082 | 0.570 (-0.512, -47%) | 0.364 (-0.719, -66%) | 0.267 (-0.815, -75%) |
| Qwen2.5-VL-7B | 64 | all at once | 2.160 | 1.781 (-0.378, -18%) | 1.781 (-0.378, -18%) | 1.781 (-0.378, -18%) |
| Qwen2.5-VL-7B | 64 | 1 unit per call | 2.159 | 1.132 (-1.027, -48%) | 0.723 (-1.436, -66%) | 0.489 (-1.670, -77%) |
| Qwen3-VL-8B | 16 | all at once | 0.606 | 0.378 (-0.229, -38%) | 0.378 (-0.228, -38%) | 0.378 (-0.229, -38%) |
| Qwen3-VL-8B | 16 | 1 unit per call | 0.610 | 0.325 (-0.285, -47%) | 0.214 (-0.396, -65%) | 0.179 (-0.431, -71%) |
| Qwen3-VL-8B | 64 | all at once | 2.393 | 1.511 (-0.882, -37%) | 1.511 (-0.882, -37%) | 1.511 (-0.882, -37%) |
| Qwen3-VL-8B | 64 | 1 unit per call | 2.400 | 1.270 (-1.130, -47%) | 0.815 (-1.585, -66%) | 0.716 (-1.684, -70%) |

More frames alone do not help: the encoder and the prefill both grow linearly with the frames, so
without chunking the saving stays at about 18 % (Qwen2.5-VL) and the stage that sets the peak does
not change. With chunking it follows the kept
tokens down to r=0.3 at every length (-47 % / -66 %), and the absolute saving grows with the video
(64 frames, r=0.3: 1.44 GB); at r=0.1 the chunked encoder and the selection step become the floor.
With the weights included (16.6 GB for Qwen2.5-VL-7B in bf16) the share of total GPU memory is
smaller: at r=0.3 the peak goes from 17.19 to 16.82 GB (-2.1 %) at 16 frames and from 18.93 to
17.49 GB (-7.6 %) at 64 frames. It should be larger with quantized weights, which we have not
measured yet.

Costs of chunked encoding, measured on the same clip (16 frames, RTX A5000):

* **Time.** Eight encoder calls instead of one add about 0.12 s to TTFT on Qwen2.5-VL-7B
  (0.83 to 0.96 s unpruned) and 0.05 s on Qwen3-VL-8B. PreViC's TTFT saving stays
  (r=0.3: -30 % / -40 % against the chunked unpruned run).
* **bf16 rounding.** In fp32 the chunked features match the all-at-once encoder to 1e-5. In bf16
  they drift apart layer by layer (patch embedding identical, mean token cosine 0.99999 after
  the first block, 0.9966 at the output for Qwen2.5-VL), because different call shapes round
  differently. Measured against the fp32 encoder, both bf16 variants are equally far off (mean
  relative error 7.6 % for both on Qwen2.5-VL, 5.7 % / 5.8 % on Qwen3-VL), and PreViC's kept set
  overlaps the fp32 kept set about as much (Jaccard 0.89-0.94 chunked vs 0.92-0.93 all at once at
  r=0.5 / 0.3, Qwen2.5-VL). Generated text is not bit-identical: in our 20 profiling runs
  (2 models, 16-64 frames, 4 settings) 10 answers changed, some in content. We have not measured
  benchmark accuracy with chunked encoding.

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
| `--vision-chunk` / `chunk_vision(units)` | quickstart, `previc.hf` | off | 1 to the number of temporal units | encode the video this many temporal units (2 frames) at a time, pruned or not; Qwen2-VL / Qwen2.5-VL / Qwen3-VL only; see [Memory by stage](#memory-by-stage) |
| `--repeats` | quickstart | `3` | ≥ 1 | timed runs per setting; the median is printed |
| `--trust-remote-code` | quickstart | off | on, off | loads the processor's code from the model repo; needed by `Qwen/Qwen4-35B-A3B` |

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
(Qwen2.5-VL-7B-Instruct, Qwen3-VL-8B-Instruct, Qwen3.5-4B, Qwen3.5-35B-A3B, Qwen4-35B-A3B,
LLaVA-OneVision-0.5B-hf, LLaVA-NeXT-Video-7B-hf, InternVL3-2B-hf; one 16-frame video, bf16):

* `retain_ratio=1.0` reproduces the unpruned greedy output token for token;
* for Qwen2.5-VL, Qwen3-VL, Qwen3.5 and Qwen4 the kept tokens are identical to the paper's research
  implementation on the same visual features;
* the pruned forward pass gives the same next-token argmax as the unpruned sequence with the
  dropped tokens masked out (for the hybrid Qwen3.5 and Qwen4 models only the argmax is expected to
  match, since their linear-attention layers do not ignore masked tokens);
* at 0.5 / 0.3 / 0.1 the prompt shrinks from 1527 to 779 / 480 / 181 tokens (Qwen2.5-VL). Answers
  stay on topic at 0.5 and 0.3; at 0.1 small models can drift (InternVL3-2B gave an off-topic
  answer on a CLEVRER clip).

The paper's LLaVA-OneVision numbers were produced with the original LLaVA-NeXT code base; the
`-hf` port here uses the same selector but its accuracy has not been re-measured yet.

| Family | `model_id` | `model_type` | Checked on |
|---|---|---|---|
| Qwen2-VL | `Qwen/Qwen2-VL-2B-Instruct` | `qwen2_vl` | same architecture |
| Qwen2-VL | `Qwen/Qwen2-VL-7B-Instruct` | `qwen2_vl` | same architecture |
| Qwen2-VL | `Qwen/Qwen2-VL-72B-Instruct` | `qwen2_vl` | same architecture |
| Qwen2.5-VL | `Qwen/Qwen2.5-VL-3B-Instruct` | `qwen2_5_vl` | same architecture |
| Qwen2.5-VL | `Qwen/Qwen2.5-VL-7B-Instruct` | `qwen2_5_vl` | **real checkpoint** |
| Qwen2.5-VL | `Qwen/Qwen2.5-VL-32B-Instruct` | `qwen2_5_vl` | same architecture |
| Qwen2.5-VL | `Qwen/Qwen2.5-VL-72B-Instruct` | `qwen2_5_vl` | same architecture |
| Qwen3-VL | `Qwen/Qwen3-VL-2B-Instruct` | `qwen3_vl` | same architecture |
| Qwen3-VL | `Qwen/Qwen3-VL-4B-Instruct` | `qwen3_vl` | same architecture |
| Qwen3-VL | `Qwen/Qwen3-VL-8B-Instruct` | `qwen3_vl` | **real checkpoint** |
| Qwen3-VL | `Qwen/Qwen3-VL-32B-Instruct` | `qwen3_vl` | same architecture |
| Qwen3-VL MoE | `Qwen/Qwen3-VL-30B-A3B-Instruct` | `qwen3_vl_moe` | same architecture |
| Qwen3-VL MoE | `Qwen/Qwen3-VL-235B-A22B-Instruct` | `qwen3_vl_moe` | same architecture |
| Qwen3.5 | `Qwen/Qwen3.5-0.8B` | `qwen3_5` | same architecture |
| Qwen3.5 | `Qwen/Qwen3.5-2B` | `qwen3_5` | same architecture |
| Qwen3.5 | `Qwen/Qwen3.5-4B` | `qwen3_5` | **real checkpoint** |
| Qwen3.5 | `Qwen/Qwen3.5-9B` | `qwen3_5` | same architecture |
| Qwen3.5 | `Qwen/Qwen3.5-27B` | `qwen3_5` | same architecture |
| Qwen3.5 MoE | `Qwen/Qwen3.5-35B-A3B` | `qwen3_5_moe` | **real checkpoint** |
| Qwen3.5 MoE | `Qwen/Qwen3.5-122B-A10B` | `qwen3_5_moe` | same architecture |
| Qwen3.5 MoE | `Qwen/Qwen3.5-397B-A17B` | `qwen3_5_moe` | same architecture |
| Qwen4 MoE | `Qwen/Qwen4-35B-A3B` | `qwen4_moe` | **real checkpoint** |
| LLaVA-OneVision | `llava-hf/llava-onevision-qwen2-0.5b-ov-hf` | `llava_onevision` | **real checkpoint** |
| LLaVA-OneVision | `llava-hf/llava-onevision-qwen2-7b-ov-hf` | `llava_onevision` | same architecture |
| LLaVA-OneVision | `llava-hf/llava-onevision-qwen2-7b-ov-chat-hf` | `llava_onevision` | same architecture |
| LLaVA-OneVision | `llava-hf/llava-onevision-qwen2-72b-ov-hf` | `llava_onevision` | same architecture |
| LLaVA-OneVision | `llava-hf/llava-onevision-qwen2-72b-ov-chat-hf` | `llava_onevision` | same architecture |
| LLaVA-NeXT-Video | `llava-hf/LLaVA-NeXT-Video-7B-hf` | `llava_next_video` | **real checkpoint** |
| LLaVA-NeXT-Video | `llava-hf/LLaVA-NeXT-Video-7B-DPO-hf` | `llava_next_video` | same architecture |
| LLaVA-NeXT-Video | `llava-hf/LLaVA-NeXT-Video-7B-32K-hf` | `llava_next_video` | same architecture |
| LLaVA-NeXT-Video | `llava-hf/LLaVA-NeXT-Video-34B-hf` | `llava_next_video` | same architecture |
| LLaVA-NeXT-Video | `llava-hf/LLaVA-NeXT-Video-34B-DPO-hf` | `llava_next_video` | same architecture |
| InternVL3 | `OpenGVLab/InternVL3-1B-hf` | `internvl` | same architecture |
| InternVL3 | `OpenGVLab/InternVL3-2B-hf` | `internvl` | **real checkpoint** |
| InternVL3 | `OpenGVLab/InternVL3-8B-hf` | `internvl` | same architecture |
| InternVL3 | `OpenGVLab/InternVL3-14B-hf` | `internvl` | same architecture |
| InternVL3 | `OpenGVLab/InternVL3-38B-hf` | `internvl` | same architecture |
| InternVL3 | `OpenGVLab/InternVL3-78B-hf` | `internvl` | same architecture |
| InternVL3.5 | `OpenGVLab/InternVL3_5-1B-HF` | `internvl` | same architecture |
| InternVL3.5 | `OpenGVLab/InternVL3_5-2B-HF` | `internvl` | same architecture |
| InternVL3.5 | `OpenGVLab/InternVL3_5-4B-HF` | `internvl` | same architecture |
| InternVL3.5 | `OpenGVLab/InternVL3_5-8B-HF` | `internvl` | same architecture |
| InternVL3.5 | `OpenGVLab/InternVL3_5-14B-HF` | `internvl` | same architecture |
| InternVL3.5 | `OpenGVLab/InternVL3_5-38B-HF` | `internvl` | same architecture |
| InternVL3.5 | `OpenGVLab/InternVL3_5-30B-A3B-HF` | `internvl` | same architecture |
| InternVL3.5 | `OpenGVLab/InternVL3_5-241B-A28B-HF` | `internvl` | same architecture |

**real checkpoint**: run end to end on that checkpoint (one 16-frame video, bf16; checks listed
above). **same architecture**: the checkpoint's `config.json` declares the listed `model_type`,
whose code path is covered by the tiny-model tests (and by the real-checkpoint run, where the
family has one); not run on that checkpoint. `-Thinking`, FP8, AWQ and GPTQ variants of these models use the same
`model_type` and are not listed separately. A family is usable once your transformers version
ships it.

Positions after pruning: the Qwen families keep the original 3-D M-RoPE position ids of the kept
tokens (Qwen3-VL also prunes its DeepStack features with the same indices); LLaVA-OneVision,
LLaVA-NeXT-Video and InternVL re-index positions compactly (1-D RoPE). Qwen3.5 and Qwen4 have
hybrid linear-attention language models (Qwen4 also has per-layer n-gram embeddings), where
removing a token is not the same as masking it; PreViC removes tokens.

`Qwen/Qwen4-35B-A3B` ships its processor and tokenizer as code in the model repo (transformers
has the model but not the processor): load the processor with `trust_remote_code=True` (in the
quick start: `--trust-remote-code`) and `pip install tiktoken xgrammar`. Its bf16 weights are
about 114 GB (the per-layer n-gram embeddings are large), so one 96 GB GPU is not enough; it was
checked on one 141 GB H200.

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
