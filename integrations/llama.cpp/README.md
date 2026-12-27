# PreViC for llama.cpp

Prunes the video tokens of a multimodal prompt before the language model sees them, with an
unmodified llama.cpp. `previc_mtmd_eval_chunks()` takes the place of libmtmd's
`mtmd_helper_eval_chunks()`: it encodes all frames of a video, runs `previc_select()` on the
embeddings, and decodes only the kept ones, each at the position it has in the unpruned prompt.

| File | |
|---|---|
| `previc-mtmd.h`, `previc-mtmd.cpp` | the helper; uses only `llama.h`, `mtmd.h`, `mtmd-helper.h` |
| `example.cpp` | `previc-mtmd-example`: asks a question about a video, unpruned and pruned, and prints tokens, times and KV-cache size |
| `test_previc_mtmd.cpp`, `check_selection.py` | the checks described below |

Tested with llama.cpp commit
[`525dba5`](https://github.com/ggml-org/llama.cpp/commit/525dba5653262812d0a607e9ef1d81a9c74a2fee)
(2026-12-25) on Linux, CPU and CUDA. libmtmd declares its API experimental, so a newer llama.cpp may
need changes here.

## Build

From the root of this repository. You need CMake 3.18+ and a C++17 compiler; `--video` also needs
`ffmpeg` and `ffprobe` in `PATH`.

```bash
cmake -S integrations/llama.cpp -B build-llama -DCMAKE_BUILD_TYPE=Release   # NVIDIA GPU: add -DGGML_CUDA=ON
cmake --build build-llama -j 8
```

This downloads the tested llama.cpp commit. To use a checkout you already have, add
`-DLLAMA_CPP_DIR=/path/to/llama.cpp`. All llama.cpp build options (`GGML_*`) work as usual.

## Run

```bash
mkdir -p models && cd models
curl -LO https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF/resolve/main/Qwen3VL-2B-Instruct-Q4_K_M.gguf
curl -LO https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF/resolve/main/mmproj-Qwen3VL-2B-Instruct-F16.gguf
cd ..
./build-llama/bin/previc-mtmd-example \
    -m models/Qwen3VL-2B-Instruct-Q4_K_M.gguf --mmproj models/mmproj-Qwen3VL-2B-Instruct-F16.gguf \
    --video assets/wild_horses.webm -r 0.5,0.3 -t 8 --repeat 1
```

On 8 CPU threads each run takes about a minute (45 frames; there is one warm-up run per setting). On an
RTX A5000 it takes about a second.

`-r` is the fraction of video tokens to keep. The run marked `stock helper` is the unmodified
`mtmd_helper_eval_chunks()`. Give frames as images with `--image f0.png --image f1.png ... --fps F`
(in temporal order, F = rate at which they were sampled) if you decode the video yourself.
`previc-mtmd-example` without arguments lists all options.

## Use it in your program

```cpp
#include "mtmd-helper.h"
#include "previc-mtmd.h"

// a video file loaded by the mtmd helper needs no preparation.
// frames you decode yourself: tag each one, then build the prompt as usual
previc_mtmd_mark_frame(bitmap, "my-video", i_frame);   // 0, 1, 2, ...

// mtmd_tokenize(mctx, chunks, ...) as usual, then
previc_mtmd_params params = previc_mtmd_default_params();
params.select.retain_ratio = 0.3;
previc_mtmd_report report;
int32_t ret = previc_mtmd_eval_chunks(mctx, lctx, chunks, n_past, seq_id, n_batch,
                                      /* logits_last */ true, &n_past, &params, &report);
if (ret == PREVIC_MTMD_REFUSED) {
    // nothing was decoded; report.message says why. Fall back to mtmd_helper_eval_chunks() if you like.
}
```

In CMake, `set(LLAMA_BUILD_MTMD ON CACHE BOOL "")` before you add your own llama.cpp (it is off by
default in a subproject), then `add_subdirectory(integrations/llama.cpp)` and link `previc-mtmd`.

The check that the prompt fits looks at the context size only. If the sequence already holds tokens
(`n_past > 0`), make sure yourself that there is room for `previc_mtmd_max_tokens()` more.

**Memory.** llama.cpp allocates the KV cache from `n_ctx` when the context is created. Pruning
shortens what is stored in it, but memory goes down only if you also create the context with a
smaller `n_ctx`. `previc_mtmd_max_tokens()` returns the size a prompt needs, before there is a
context; the example uses it.

**`merge_batches`** (`--merge-batches`). By default the helper makes one decode call per chunk, like
the stock helper. Qwen-VL prompts have text between the frames, so 16 frames already mean 17 calls,
and with few kept tokens per frame the calls themselves cost more than the tokens. With
`merge_batches` text and kept tokens share batches. This is faster, most of all on a GPU, but
llama.cpp's results depend on how the prompt is split into batches, so answers can be worded
differently from the default (also at ratio 1). In the 12 cases tested, the
largest change of a logit was 0.46 to 2.18 (the logits span about 30), against 0 to 1.45 for changing
`n_batch` to 32; the most likely token never changed. For models that reject such batches there is a
fallback to the default. No tested model needed it, so it is untested, and it does not apply when a
still image precedes the video (the call then fails).

## What is supported

| | |
|---|---|
| Tested | Qwen3-VL (2B, 4B), Qwen2.5-VL (7B): M-RoPE, each kept token keeps its original (t, y, x). InternVL3 (1B), one position per token: kept tokens are renumbered consecutively, because llama.cpp rejects gaps |
| Should work, not tested | other causal models with one of these two position layouts and one image chunk per frame or frame pair |
| Still images in the same prompt | decoded unpruned |

These are refused with a message, before anything is decoded (`PREVIC_MTMD_REFUSED`):

* prompts without a tagged video, or a video with fewer than two image chunks (Qwen-VL puts two
  frames in a chunk, so it needs at least three frames);
* prompts with audio, and encoder-decoder language models;
* models that decode images with a non-causal mask (Gemma 3);
* other position layouts (HunyuanOCR, for example);
* frames that llama.cpp cuts into several tiles. SmolVLM2 did this at every size tried here. InternVL does it for
  frames larger than one tile: resize them to at most 448x448 first;
* videos whose frames have different token grids.

Not covered: `llama-server` and `llama-mtmd-cli` do not use this helper. Models whose chunks contain
separator tokens, such as row breaks, have not been examined; PreViC would treat these like any other token.

## Measurements

16 frames of [`assets/wild_horses.webm`](../../assets/) at 640x360, default question, Q4_K_M language
model, F16 projector, `n_batch` 2048, `n_ubatch` 512, 8 threads, 48 new tokens, greedy.
The `--video` command above samples 45 frames, not 16; for these tables 16 evenly spaced frames were saved as
PNG and passed with `--image ... --fps 0.667`. TTFT = vision encoder +
selection + prefill + first token; reading and resizing the frames is not included. Change is against the stock helper.

**CPU**, 8 threads on an AMD EPYC 7313 (AVX2 build), median of 3 runs:

| Model | Setting | video tokens | KV cache (MiB) | prefill | TTFT | TTFT, `--merge-batches` |
|---|---|---:|---:|---:|---:|---:|
| Qwen3-VL-2B | stock helper | 1760 | 202 | - | 18.1 s | - |
|  | r = 1 | 1760 | 202 | 8.4 s | 18.0 s (-0 %) | 17.6 s (-3 %) |
|  | r = 0.5 | 880 | 105 (-48 %) | 4.4 s | 14.0 s (-22 %) | 13.5 s (-25 %) |
|  | r = 0.3 | 528 | 67 (-67 %) | 2.9 s | 12.5 s (-31 %) | 12.0 s (-33 %) |
|  | r = 0.1 | 176 | 28 (-86 %) | 1.4 s | 11.0 s (-39 %) | 10.6 s (-41 %) |
| Qwen2.5-VL-7B | stock helper | 2392 | 133 | - | 66.4 s | - |
|  | r = 1 | 2392 | 133 | 44.1 s | 66.6 s (+0 %) | 64.4 s (-3 %) |
|  | r = 0.5 | 1196 | 67 (-49 %) | 22.1 s | 44.6 s (-33 %) | 43.0 s (-35 %) |
|  | r = 0.3 | 718 | 41 (-69 %) | 13.9 s | 36.5 s (-45 %) | 34.7 s (-48 %) |
|  | r = 0.1 | 239 | 15 (-89 %) | 5.6 s | 28.2 s (-58 %) | 26.9 s (-60 %) |

**GPU**, RTX A5000 24 GB, CUDA, model and projector fully offloaded, median of 5 runs:

| Model | Setting | video tokens | KV cache (MiB) | prefill | TTFT | TTFT, `--merge-batches` |
|---|---|---:|---:|---:|---:|---:|
| Qwen3-VL-2B | stock helper | 1760 | 202 | - | 381 ms | - |
|  | r = 1 | 1760 | 202 | 207 ms | 434 ms (+14 %) | 395 ms (+4 %) |
|  | r = 0.5 | 880 | 105 (-48 %) | 149 ms | 397 ms (+4 %) | 336 ms (-12 %) |
|  | r = 0.3 | 528 | 67 (-67 %) | 112 ms | 354 ms (-7 %) | 310 ms (-19 %) |
|  | r = 0.1 | 176 | 28 (-86 %) | 75 ms | 316 ms (-17 %) | 269 ms (-29 %) |
| Qwen3-VL-4B | stock helper | 1760 | 259 | - | 565 ms | - |
|  | r = 1 | 1760 | 259 | 388 ms | 628 ms (+11 %) | 592 ms (+5 %) |
|  | r = 0.5 | 880 | 135 (-48 %) | 267 ms | 529 ms (-6 %) | 446 ms (-21 %) |
|  | r = 0.3 | 528 | 86 (-67 %) | 206 ms | 467 ms (-17 %) | 383 ms (-32 %) |
|  | r = 0.1 | 176 | 36 (-86 %) | 144 ms | 403 ms (-29 %) | 314 ms (-44 %) |
| Qwen2.5-VL-7B | stock helper | 2392 | 133 | - | 1226 ms | - |
|  | r = 1 | 2392 | 133 | 715 ms | 1264 ms (+3 %) | 1133 ms (-8 %) |
|  | r = 0.5 | 1196 | 67 (-49 %) | 414 ms | 1027 ms (-16 %) | 913 ms (-26 %) |
|  | r = 0.3 | 718 | 41 (-69 %) | 295 ms | 906 ms (-26 %) | 792 ms (-35 %) |
|  | r = 0.1 | 239 | 15 (-89 %) | 193 ms | 803 ms (-34 %) | 680 ms (-45 %) |

<details>
<summary>GPU, the whole clip sampled at 2 frames per second (45 frames, <code>--video ... --fps 2</code>)</summary>

| Model | Setting | video tokens | KV cache (MiB) | prefill | TTFT | TTFT, `--merge-batches` |
|---|---|---:|---:|---:|---:|---:|
| Qwen3-VL-2B | stock helper | 5060 | 577 | - | 1144 ms | - |
|  | r = 1 | 5060 | 577 | 624 ms | 1280 ms (+12 %) | 1096 ms (-4 %) |
|  | r = 0.5 | 2530 | 300 (-48 %) | 426 ms | 1153 ms (+1 %) | 956 ms (-16 %) |
|  | r = 0.3 | 1518 | 189 (-67 %) | 312 ms | 1031 ms (-10 %) | 883 ms (-23 %) |
|  | r = 0.1 | 506 | 78 (-86 %) | 208 ms | 912 ms (-20 %) | 782 ms (-32 %) |
| Qwen3-VL-4B | stock helper | 5060 | 742 | - | 1715 ms | - |
|  | r = 1 | 5060 | 742 | 1184 ms | 1874 ms (+9 %) | 1654 ms (-4 %) |
|  | r = 0.5 | 2530 | 386 (-48 %) | 792 ms | 1559 ms (-9 %) | 1268 ms (-26 %) |
|  | r = 0.3 | 1518 | 243 (-67 %) | 588 ms | 1342 ms (-22 %) | 1075 ms (-37 %) |
|  | r = 0.1 | 506 | 101 (-86 %) | 398 ms | 1149 ms (-33 %) | 880 ms (-49 %) |
| Qwen2.5-VL-7B | stock helper | 6877 | 382 | - | 3633 ms | - |
|  | r = 1 | 6877 | 382 | 2169 ms | 3740 ms (+3 %) | 3335 ms (-8 %) |
|  | r = 0.5 | 3438 | 194 (-49 %) | 1246 ms | 3034 ms (-16 %) | 2651 ms (-27 %) |
|  | r = 0.3 | 2063 | 119 (-69 %) | 880 ms | 2661 ms (-27 %) | 2312 ms (-36 %) |
|  | r = 0.1 | 688 | 44 (-89 %) | 542 ms | 2320 ms (-36 %) | 1969 ms (-46 %) |
</details>

* **The vision encoder still sees every frame**, so its time stays. It is about half of the
  unpruned TTFT for Qwen3-VL-2B, which limits what pruning can save there.
* **Selection runs on the CPU**, also in a CUDA build: 30-80 ms for 16 frames with 8 threads. On a fast GPU
  with a small model this can cancel the gain: Qwen3-VL-2B at r = 0.5 is not faster than the stock
  helper without `--merge-batches`.
* **r = 1 measures the overhead of the helper.** Nothing is pruned. On the GPU it is slower than the stock helper;
  about a third of the difference is the selection itself, the rest was not broken down (the embeddings also go
  through host memory). On the CPU there is no measurable difference.
* One clip and one question show that the pipeline works; they say nothing about accuracy on a benchmark.

Answers of Qwen3-VL-2B on the GPU (default batches, cut at 48 tokens):

```text
[stock helper] A herd of horses is running across a dry, grassy plain. The horses are moving in a line, kicking up dust as they go. A lone rider on a horse appears in the distance, following the herd. The rider and horse
[PreViC r=1] A herd of horses is running across a dry, grassy plain. The horses are moving in a line, kicking up dust as they go. A lone rider on a horse appears in the distance, following the herd. The rider and horse
[PreViC r=0.5] A herd of horses is running across a dry, grassy field. The horses are moving at a fast pace, kicking up dust as they go. A lone rider on a horse is seen walking through the field, following the herd. The
[PreViC r=0.3] A herd of horses is running across a dry, grassy field. The horses are scattered across the field, with some running in a line and others breaking away from the group. A rider on a horse is seen in the distance, and
[PreViC r=0.1] The video begins with a wide shot of a vast, arid landscape. In the distance, a group of horses is seen running across the terrain. The horses are scattered, with some closer to the camera and others further away. As the
```

At r = 0.5 and 0.3 the other models stay on topic too (Qwen3-VL-4B takes the horses for zebras on these 16
frames, with the stock helper as well). **At r = 0.1 pruning causes errors:** Qwen2.5-VL-7B no longer mentions
the horses, and on the whole clip Qwen3-VL-4B adds zebras that the stock run does not.

## Checks

```bash
cmake -S integrations/llama.cpp -B build-llama -DPREVIC_LLAMA_BUILD_TESTS=ON
cmake --build build-llama -j 8
./build-llama/bin/test-previc-mtmd model.gguf mmproj.gguf ok            # refusals and positions
mkdir -p DIR
./build-llama/bin/previc-mtmd-example ... -r 1,0.5,0.3 --dump DIR       # r = 1 against the stock helper
python integrations/llama.cpp/check_selection.py DIR                    # needs: pip install ".[torch]"
```

On the commit above, CPU and CUDA:

* **r = 1 gives the same token ids as `mtmd_helper_eval_chunks()`** (48 greedy tokens or up to the end of the
  answer) for Qwen3-VL-2B, Qwen2.5-VL-7B and InternVL3-1B, and for Qwen3-VL-4B on CUDA (default batches).
* **The kept indices equal `previc.select`** (torch and C backends) on the dumped embeddings of
  Qwen3-VL-2B, Qwen2.5-VL-7B and InternVL3-1B, at every ratio run.
* **Positions:** the logits after a pruned prompt are bit-identical to those of a reference that copies the
  same rows one by one with libmtmd's `mtmd_batch_transfer_output()`.
* **Refusals:** each case in the list above except encoder-decoder models was provoked and left the KV cache empty.
