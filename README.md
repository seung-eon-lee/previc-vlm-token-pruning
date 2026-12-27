# PreViC: visual token pruning for video VLMs

**PreViC removes 50 to 90 % of the visual tokens of a video before they reach the language model of
a vision-language model (VLM), with no training, no weight changes and one extra line of code.** It
keeps the tokens that cannot be predicted from a few anchor frames and drops the rest.
ICLR 2027 paper, Apache-2.0 code.

<!-- HERO_IMAGE -->

| Visual tokens kept | 100 % (unpruned) | 50 % | 30 % | 10 % |
|---|---:|---:|---:|---:|
| **Accuracy (%)**, from the paper | | | | |
| LLaVA-OneVision 7B | 58.86 | 59.16 | 59.38 | 57.36 |
| LLaVA-OneVision 0.5B | 41.14 | 41.00 | 41.10 | 40.80 |
| Qwen2.5-VL 7B | 61.80 | 60.69 | 59.62 | 57.13 |
| Qwen3-VL 8B | 65.84 | 65.05 | 63.55 | 60.27 |
| **Cost**, Qwen2.5-VL 7B, this package | | | | |
| Time to first token | 0.834 s | 0.646 s (-23 %) | 0.559 s (-33 %) | 0.501 s (-40 %) |
| KV cache | 0.141 GB | 0.073 GB (-48 %) | 0.045 GB (-68 %) | 0.018 GB (-87 %) |
| Peak GPU memory, weights included | 17.19 GB | 17.09 GB | 17.09 GB | 17.09 GB |

* **Accuracy** is the mean of MVBench, Video-MME, EgoSchema and LongVideoBench at up to 32 frames,
  measured with the paper's research code and not re-measured with this package.
* **Against ten other pruning methods**, PreViC has the highest average at 12 of the 15 settings
  tested on the first three models. It does not win everywhere: on Qwen3-VL 8B, ApET is 0.4 to 0.6
  points higher. All tables, including the losses: [docs/results.md](docs/results.md).
* **Cost** is from the [quick start](#quick-start) below (16 frames, one RTX A5000). Peak memory
  hardly moves because weights and the vision encoder dominate it; [docs/memory.md](docs/memory.md)
  shows how to bring it down.

## Install

```bash
pip install "previc[hf] @ git+https://github.com/seung-eon-lee/previc-vlm-token-pruning"
pip install accelerate torchvision av    # needed by the examples below
```

<!-- PYPI -->

## Use it

If you already run a video model with transformers, add one line. Inputs and outputs stay the same:

```python
import previc

model = previc.hf.wrap(model, retain_ratio=0.3)    # keep 30 % of the visual tokens
out = model.generate(**inputs, max_new_tokens=64)  # as before
```

A complete example, from a video file to an answer:

```python
import av
import numpy as np
from transformers import AutoModelForImageTextToText, AutoProcessor
import previc

model_id = "Qwen/Qwen2.5-VL-7B-Instruct"
processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForImageTextToText.from_pretrained(model_id, dtype="auto", device_map="auto")
model = previc.hf.wrap(model, retain_ratio=0.3)

# 16 evenly spaced frames and their timing
with av.open("my_video.mp4") as video:
    fps = float(video.streams.video[0].average_rate)
    frames = [f.to_ndarray(format="rgb24") for f in video.decode(video=0)]
idx = np.linspace(0, len(frames) - 1, 16).round().astype(int)
meta = {"fps": fps, "total_num_frames": len(frames), "frames_indices": idx.tolist(), "duration": len(frames) / fps}

question = "Describe what happens in this video."
messages = [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": question}]}]
prompt = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
inputs = processor(text=[prompt], videos=[np.stack([frames[i] for i in idx])], video_metadata=[meta],
                   do_sample_frames=False, return_tensors="pt").to(model.device)

out = model.generate(**inputs, max_new_tokens=64)
print(processor.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
report = model.previc_last_report
print(report.visual_tokens_before, "->", report.visual_tokens_after, "visual tokens")
```

`model.generate(..., previc_ratio=0.5)` changes the ratio for one call and `previc_ratio=None`
turns pruning off. InternVL also needs `wrap(..., processor=processor)`. This example was run with
Qwen2.5-VL and Qwen3-VL; `examples/quickstart.py` also handles processors without frame timing (LLaVA,
InternVL). Every option:
[docs/options.md](docs/options.md).

## Quick start

The repository ships a 22-second public-domain clip ([`assets/wild_horses.webm`](assets/), U.S. BLM
footage). `examples/quickstart.py` runs the model on it once unpruned and once per retain ratio,
and prints token counts, time, memory and answers:

```bash
git clone https://github.com/seung-eon-lee/previc-vlm-token-pruning && cd previc-vlm-token-pruning
pip install ".[hf]" accelerate torchvision av
python examples/quickstart.py        # default: Qwen/Qwen2.5-VL-7B-Instruct, 16 frames, ratios 0.5 0.3 0.1
```

<!-- COLAB -->

Output on one RTX A5000 (24 GB, bf16):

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

How to read it:

* **`TTFT`** is the time to the first generated token, **`time`** the whole `generate` call. Both
  include vision encoding and PreViC's own selection, but not reading the video file.
* **TTFT falls less than the token count** because the vision encoder still sees every frame. On a
  short prompt like this one decoding dominates the total time; the prefill and KV-cache savings
  grow with the number of frames.
* **Timings depend on the software.** The run above used PyTorch 2.11; a fresh install with PyTorch
  2.16 on the same GPU model gave the same token counts and TTFT changes of -21 / -31 / -38 %.
* **`peak mem` includes the model weights** and falls by about 1 % here. The KV cache (prompt plus
  48 new tokens) shrinks with the tokens. [docs/memory.md](docs/memory.md) breaks the peak down by
  stage and shows chunked video encoding, which lets it fall too.
* **Answers change.** They stay on topic at 0.5 and 0.3 here, but at 0.1 Qwen2.5-VL starts with a
  single rider instead of the herd of horses. Check the ratio on your own task.

## Supported models

Needs `transformers>=5.18`; the integration is experimental. `previc.hf.wrap` works on:

| Family | Example `model_id` | Run on a real checkpoint |
|---|---|---|
| Qwen2-VL | `Qwen/Qwen2-VL-7B-Instruct` | no |
| Qwen2.5-VL | `Qwen/Qwen2.5-VL-7B-Instruct` | 7B |
| Qwen3-VL, Qwen3-VL MoE | `Qwen/Qwen3-VL-8B-Instruct` | 8B |
| Qwen3.5, Qwen3.5 MoE | `Qwen/Qwen3.5-4B` | 4B, 35B-A3B |
| Qwen4 MoE | `Qwen/Qwen4-35B-A3B` | 35B-A3B |
| LLaVA-OneVision | `llava-hf/llava-onevision-qwen2-7b-ov-hf` | 0.5B |
| LLaVA-NeXT-Video | `llava-hf/LLaVA-NeXT-Video-7B-hf` | 7B |
| InternVL3, InternVL3.5 | `OpenGVLab/InternVL3-2B-hf` | InternVL3-2B |

<!-- MODELS_NEW -->

Families without a real-checkpoint run are covered by tests on tiny random-weight models.
[docs/supported_models.md](docs/supported_models.md) lists all 46 model ids one by one, what was
checked, and the notes per family.

## Without transformers

On the visual features of any model (torch or numpy, `[frames, tokens per frame, hidden]`, after
the projector):

```python
import torch, previc

feats = torch.randn(16, 196, 896)
sel = previc.select(feats, retain_ratio=0.3)    # which tokens to keep
kept = feats.reshape(-1, 896)[sel.indices]      # [K, 896], original order
print(sel.target_tokens, sel.realized_tokens, sel.kept_per_frame)
```

From C or C++, with the dependency-free C99 library in [`core/`](core/) (OpenMP optional):

```c
#include "previc.h"
previc_params p = previc_default_params();
p.retain_ratio = 0.3;
int32_t cap = previc_max_keep(F, T, &p);
int32_t *keep = malloc(cap * sizeof *keep);
previc_report rep;
int32_t k = previc_select(feats, F, T, D, D, &p, keep, cap, NULL, &rep);  // feats: float[F*T*D]
```

<!-- LLAMACPP -->

A llama.cpp integration for `libmtmd` video embeddings is in progress.

## How it works

1. **Anchor frames.** The first frame and the frame that changes most from its predecessor.
2. **Prediction.** Every token of the other frames is reconstructed from its 4 most similar anchor
   tokens (ridge regression). What cannot be reconstructed is new information.
3. **Budget.** 30 % of the kept tokens come from the anchor frames, the rest are the tokens with
   the largest reconstruction error. Every frame keeps at least 4 tokens.

PreViC does not look at the question, so one pruned video can serve many questions. It is a video
method: a single image has no other frame to predict from and takes a simpler spatial rule in the
Qwen and InternVL families (`images="auto"`, only when the request has no video), and images of the
LLaVA families are passed through unpruned.

## Documentation

| Page | Content |
|---|---|
| [docs/results.md](docs/results.md) | accuracy and speed from the paper, against ten baselines, and where PreViC loses |
| [docs/supported_models.md](docs/supported_models.md) | every `model_id`, what was checked, notes per family |
| [docs/memory.md](docs/memory.md) | GPU memory by stage; chunked video encoding and its costs |
| [docs/options.md](docs/options.md) | every option, its range and its effect on accuracy; budget modes |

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

<sub>Keywords: visual token pruning, token compression, token merging alternative, video LLM
acceleration, efficient multimodal inference, KV-cache reduction, edge AI, Qwen2.5-VL, Qwen3-VL,
LLaVA-OneVision, InternVL, llama.cpp.</sub>
