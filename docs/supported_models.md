# Supported models (Hugging Face)

[Back to the README](../README.md)

The Hugging Face integration (`previc.hf`) is experimental.

Requires `transformers>=5.20`. A family is usable only once your transformers version ships it. On Python 3.10 pip installs transformers 5.20.2 (5.21 and later need Python 3.11), which has no Qwen4 and cannot run SmolVLM2. Every family below is tested with tiny random-weight models: the
pruned forward pass must equal the unpruned sequence with the dropped tokens masked out, and
`generate` (greedy, beam search, batches) must run end to end. On real checkpoints
(Qwen2.5-VL-7B-Instruct, Qwen3-VL-8B-Instruct, Qwen3.5-4B, Qwen3.5-35B-A3B, Qwen4-35B-A3B,
LLaVA-OneVision-0.5B-hf, LLaVA-NeXT-Video-7B-hf, InternVL3-2B-hf, SmolVLM2-500M-Video-Instruct,
SmolVLM2-2.2B-Instruct, GLM-4.1V-9B-Thinking, VideoLLaMA3-2B-Image-HF, Gemma-4-E2B-it,
Gemma-4-12B-it; one 16-frame video, bf16):

* `retain_ratio=1.0` reproduces the unpruned greedy output token for token;
* for Qwen2.5-VL, Qwen3-VL, Qwen3.5, Qwen4 and GLM-4.1V the kept tokens are identical to the paper's research
  implementation on the same visual features;
* the pruned forward pass gives the same next-token argmax as the unpruned sequence with the
  dropped tokens masked out (for the hybrid Qwen3.5 and Qwen4 models only the argmax is expected to
  match, since their linear-attention layers do not ignore masked tokens; the same holds for Gemma 4
  prompts longer than its sliding attention window, where masked tokens still take up window space);
* at 0.5 / 0.3 / 0.1 the prompt shrinks from 1527 to 779 / 480 / 181 tokens (Qwen2.5-VL). In
  these single-clip runs Qwen, LLaVA and InternVL answers stay on topic at 0.5 and 0.3; at 0.1 small
  models can drift (InternVL3-2B gave an off-topic answer on a CLEVRER clip). SmolVLM2 already lost
  the main subject at 0.3 (the 2.2B model no longer mentions the animals in the bundled clip): start
  at 0.5 there.

Benchmark accuracy has not been re-measured with this integration for any model; the accuracy
numbers in [results.md](results.md) come from the paper's research code (for LLaVA-OneVision, the
original LLaVA-NeXT code base).

## Every `model_id`

| Family | `model_id` | `model_type` | Checked on |
|---|---|---|---|
| Qwen2-VL | `Qwen/Qwen2-VL-2B-Instruct` | `qwen2_vl` | same architecture |
| Qwen2-VL | `Qwen/Qwen2-VL-7B-Instruct` | `qwen2_vl` | same architecture |
| Qwen2-VL | `Qwen/Qwen2-VL-72B-Instruct` | `qwen2_vl` | same architecture |
| Qwen2.5-VL | `Qwen/Qwen2.5-VL-3B-Instruct` | `qwen2_5_vl` | same architecture |
| Qwen2.5-VL | `Qwen/Qwen2.5-VL-7B-Instruct` | `qwen2_5_vl` | **real checkpoint** |
| Qwen2.5-VL | `Qwen/Qwen2.5-VL-32B-Instruct` | `qwen2_5_vl` | same architecture |
| Qwen2.5-VL | `Qwen/Qwen2.5-VL-72B-Instruct` | `qwen2_5_vl` | same architecture |
| Qwen3-VL | `Qwen/Qwen3-VL-2B-Instruct` | `qwen3_vl` | **notebook** |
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
| SmolVLM2 | `HuggingFaceTB/SmolVLM2-256M-Video-Instruct` | `smolvlm` | same architecture |
| SmolVLM2 | `HuggingFaceTB/SmolVLM2-500M-Video-Instruct` | `smolvlm` | **real checkpoint** |
| SmolVLM2 | `HuggingFaceTB/SmolVLM2-2.2B-Instruct` | `smolvlm` | **real checkpoint** |
| GLM-4.1V | `zai-org/GLM-4.1V-9B-Thinking` | `glm4v` | **real checkpoint** |
| GLM-4.1V | `zai-org/GLM-4.1V-9B-Base` | `glm4v` | same architecture |
| GLM-4.6V | `zai-org/GLM-4.6V-Flash` | `glm4v` | same architecture |
| GLM-4.5V | `zai-org/GLM-4.5V` | `glm4v_moe` | same architecture |
| GLM-4.6V | `zai-org/GLM-4.6V` | `glm4v_moe` | same architecture |
| VideoLLaMA3 | `lkhl/VideoLLaMA3-2B-Image-HF` | `video_llama_3` | **real checkpoint** |
| VideoLLaMA3 | `lkhl/VideoLLaMA3-7B-Image-HF` | `video_llama_3` | same architecture |
| Gemma 4 | `google/gemma-4-E2B-it` | `gemma4` | **real checkpoint** |
| Gemma 4 | `google/gemma-4-E4B-it` | `gemma4` | same architecture |
| Gemma 4 | `google/gemma-4-26B-A4B-it` | `gemma4` | same architecture |
| Gemma 4 | `google/gemma-4-31B-it` | `gemma4` | same architecture |
| Gemma 4 | `google/gemma-4-12B-it` | `gemma4_unified` | **real checkpoint** |

**real checkpoint**: run end to end on that checkpoint (one 16-frame video, bf16; checks listed
above). **notebook**: run end to end in fp16 in
[`examples/previc_quickstart.ipynb`](../examples/previc_quickstart.ipynb); the checks above were not done
on it. **same architecture**: the checkpoint's `config.json` declares the listed `model_type`,
whose code path is covered by the tiny-model tests (and by the real-checkpoint run, where the
family has one); not run on that checkpoint. `-Thinking`, FP8, AWQ and GPTQ variants of these models use the same
`model_type` and are not listed separately. A family is usable once your transformers version
ships it.

## Notes per family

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

GLM-4V keeps the original 3-D position ids of the kept tokens, like Qwen. SmolVLM2, VideoLLaMA3 and
Gemma 4 re-index positions compactly.

* **SmolVLM2** writes frames as images after `Frame from mm:ss:`, so pass the processor:
  `previc.hf.wrap(model, processor=processor)`. Needs `transformers>=5.21` (Python 3.11 or newer).
* **GLM-4V** uses one placeholder id for images and videos; transformers cannot take both in one
  call, so send them in separate calls.
* **VideoLLaMA3**: the processor has its own token compressor, on by default, which drops patches
  that barely changed since the previous frame. PreViC takes its place and needs the full video, so
  always call the processor with `use_token_compression=False` (the example scripts do). If the
  compressor has dropped tokens, PreViC raises an error. Only checkpoints in the native transformers
  format work (the community conversions `lkhl/...-HF`, which are the "Image" variants); the original
  `DAMO-NLP-SG/VideoLLaMA3-*` repos use custom code and are not supported.
* **Gemma 4** is tested from `transformers` 5.23 (Python 3.11 or newer). Some of its layers use a
  sliding attention window counted in tokens, so after pruning the window reaches further back in the
  video. The 12B model has no vision transformer: PreViC then works on projected image patches.
  On E2B pruning saves little (6 to 7 % of TTFT on the bundled clip, no peak memory).
