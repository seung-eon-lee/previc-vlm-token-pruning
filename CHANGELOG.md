# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html). Before 1.0, a minor version may change
the API.

## [Unreleased]

Content of the first release, 0.1.0.

### Added

- `previc.select` and `previc.prune`: choose the visual tokens of one video at a given retain
  ratio, from a torch tensor or a numpy array; budget modes `paper` (default) and `exact`.
- `libprevic`: C99 library without dependencies (OpenMP optional) with a C++17 header, tested on
  Linux, macOS and Windows; the Python package calls it through ctypes for numpy inputs.
- `previc.hf.wrap` / `prune_inputs` (experimental): drop-in pruning for `generate` of Hugging Face
  transformers models: Qwen2-VL, Qwen2.5-VL, Qwen3-VL (dense and MoE), Qwen3.5 (dense and MoE),
  Qwen4 (dense and MoE), LLaVA-OneVision, LLaVA-NeXT-Video, InternVL, SmolVLM2,
  GLM-4.1V / 4.5V / 4.6V, VideoLLaMA3 and Gemma 4.
- `previc.hf.chunk_vision`: encode a video a few temporal units at a time to lower the vision
  encoder's peak memory (Qwen2-VL, Qwen2.5-VL, Qwen3-VL).
- Selection scores tokens in blocks, so its temporary memory is bounded; the kept tokens do not
  change.
- `examples/quickstart.py` with a bundled public-domain clip: token counts, time to first token,
  peak memory and KV-cache size against the unpruned model. `examples/memory_profile.py`: peak
  memory per stage and per module.
- `integrations/llama.cpp`: a helper that prunes video tokens with an unmodified llama.cpp, with an
  example program and tests.
- `examples/visualize.py` draws the kept tokens on the video; `examples/previc_quickstart.ipynb` is
  a notebook for a small GPU.
- Packaging for PyPI: wheels for Linux (x86_64, aarch64), macOS (arm64, x86_64) and Windows (x64),
  `CITATION.cff`, contribution guide and issue templates.

[Unreleased]: https://github.com/seung-eon-lee/previc-vlm-token-pruning/commits/main
