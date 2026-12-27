# Options

[Back to the README](../README.md)

`PreViCConfig` options are passed as `previc.hf.wrap(model, retain_ratio=0.3,
config=previc.PreViCConfig(...))` or `previc.select(feats, 0.3, config)`; names starting with `--`
are flags of [`examples/quickstart.py`](../examples/quickstart.py). The defaults are the paper's
configuration, used unchanged for every model, benchmark and ratio there.

## What to keep: ratio and selection

| Name | Where | Default | Range | Notes |
|---|---|---|---|---|
| `--ratios` / `retain_ratio` | `wrap`, `select`, quick start | `0.3` (`wrap`), no default (`select`), `0.5 0.3 0.1` (quick start) | above 0, up to 1.0 | fraction of visual tokens kept; values below 0.05 are raised to 0.05; the paper evaluated 0.1 to 0.8 |
| `previc_ratio` | `model.generate` of a wrapped model | the ratio given to `wrap` | same | overrides the ratio for one call; `1.0` or `None` turns pruning off |
| `--n-anchors` / `n_anchors` | `PreViCConfig` | `2` | ≥ 1 | number of anchor frames; frame 0 is always one |
| `--anchor-share` / `anchor_share` | `PreViCConfig` | `0.3` | 0.0 to 1.0 | share of the budget spent on anchor tokens |
| `--knn` / `knn` | `PreViCConfig` | `4` | ≥ 1 | anchor tokens used to predict each token |
| `--min-keep-per-frame` / `min_keep_per_frame` | `PreViCConfig` | `4` | ≥ 0 | per-frame floor so no frame disappears |
| `ridge_eps` | `PreViCConfig` | `1e-3` | > 0 | ridge λ = max(eps, eps·mean diag(BBᵀ)) |
| `--budget-mode` / `budget_mode` | `PreViCConfig` | `paper` | `paper`, `exact` | see [Budget modes](#budget-modes) |

### How sensitive is accuracy to them?

From the paper (Table 17): MVBench accuracy on LLaVA-OneVision 7B at ratio 0.3, one setting changed
at a time, in percentage points against the default. No single change beat the defaults.

| Setting | Value (change in accuracy) |
|---|---|
| `n_anchors` (default 2) | 1 (-0.15), 3 (-0.50) |
| `anchor_share` (default 0.3) | 0 (-1.28), 0.15 (-0.53), 0.5 (0.00) |
| `knn` (default 4) | 1 (-0.08), 2 (-0.15), 8 (-0.28) |
| ridge λ (default adaptive) | fixed 0.001 (-0.13), fixed 0.01 (-0.13) |

This is one model, one benchmark and one ratio; the paper's worst-case standard error for MVBench
is 0.79 points, and only `anchor_share=0` loses more than that.

### Budget modes

For `F` frames of `T` tokens the target is `K = round(F·T·ratio)`, at least `min_keep_per_frame·F` and
at most `F·T`. `anchor_share` of it goes to anchor tokens, the rest to the other frames.

* `budget_mode="paper"` (default) reproduces the paper: the per-frame floor can add up to
  `min_keep_per_frame` tokens per frame (4 by default) above the target, and at very high ratios
  the result can fall slightly short.
* `budget_mode="exact"` always returns exactly `previc.target_count(F, T, ratio)` tokens, trimming
  or adding the tokens closest to the decision boundary. Use it when a runtime needs a fixed shape.

## Hugging Face integration

| Name | Where | Default | Values | Notes |
|---|---|---|---|---|
| `images` | `wrap`, `prune_inputs` | `auto` | `auto`, `fallback`, `keep` | image inputs: `auto` prunes them only when the request has no video, `fallback` always, `keep` never |
| `processor` | `wrap`, `prune_inputs` | `None` | the model's processor | needed only by InternVL and SmolVLM2 (frames are marked in text) |
| `units` / `--vision-chunk` | `previc.hf.chunk_vision(model, units)`, quick start | off | 1 to the number of temporal units | encode the video this many temporal units (2 frames each) at a time, pruned or not; Qwen2-VL, Qwen2.5-VL and Qwen3-VL only; see [memory.md](memory.md#encode-the-video-in-chunks) |

`previc.hf.unwrap(model)` and `previc.hf.unchunk_vision(model)` undo the two calls.

## Quick-start script only

| Name | Default | Values | Notes |
|---|---|---|---|
| `--model` | `Qwen/Qwen2.5-VL-7B-Instruct` | any id in [supported_models.md](supported_models.md), or a local path | |
| `--video` | `assets/wild_horses.webm` | any file PyAV can read | |
| `--question` | `Describe what happens in this video.` | any text | |
| `--frames` | `16` | ≥ 1 | frames sampled from the video; the paper used at most 32 |
| `--max-new-tokens` | `48` | ≥ 1 | |
| `--repeats` | `3` | ≥ 1 | timed runs per setting; the median is printed |
| `--trust-remote-code` | off | on, off | loads the processor's code from the model repo; needed by `Qwen/Qwen4-35B-A3B` |
