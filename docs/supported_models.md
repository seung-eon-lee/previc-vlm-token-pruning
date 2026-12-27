# Supported models (Hugging Face)

[Back to the README](../README.md)

The Hugging Face integration (`previc.hf`) is experimental.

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
