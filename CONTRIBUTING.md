# Contributing

Bug reports, model requests and pull requests are welcome. For a larger change, please open an
issue first.

## Set up and test

```bash
git clone https://github.com/seung-eon-lee/previc-vlm-token-pruning && cd previc-vlm-token-pruning
uv venv && uv pip install ".[hf,test]"      # builds the C core; needs a C compiler
uv run --no-sync pytest tests               # CPU only, no model download
```

The package is not installed in editable mode: run `uv pip install .` again after a change.

| Test | Covers |
|---|---|
| `tests/test_native.py` | C core through ctypes, numpy only; also run on every release wheel |
| `tests/test_core.py` | selection invariants, C core against the torch backend, fixture from the paper's code |
| `tests/test_hf.py` | every model family, with tiny random-weight models |
| `cmake -S . -B build && cmake --build build && ctest --test-dir build` | C and C++ API |

The fixtures in `tests/data/` pin the published method. A change that alters them changes the
method, so please explain it in an issue instead of regenerating them.

## Add a model adapter

Adapters live in `python/previc/hf/adapters.py`. The model must already be supported by
`transformers`, with `get_video_features` (or `get_image_features`).

1. Subclass `Adapter`, or the closest existing adapter, and set `model_types` (the `model_type`
   values in `config.json`), `position_kind` (`"mrope"` to keep the model's own 3-D positions,
   `"1d"` to re-index them) and `supports_images`.
2. Implement `video_items`: for each video, in placeholder order, an `ItemLayout` with the number of
   frames, the tokens per frame, and the number of structural tokens at the end that must always
   stay (`n_suffix`).
3. Override only what differs: `rebuild` if the model carries extra features per visual token,
   `full_positions` for M-RoPE models, `groups` if the frames are not one span per video (see
   `InternVLAdapter`).
4. Add an instance to the registration loop at the end of the file.
5. In `tests/test_hf.py`, add a tiny random-weight model of the family to `FAMILIES` and its inputs
   to `make_inputs`. The shared tests then check that
   - `retain_ratio=1.0` gives the unpruned logits;
   - the pruned forward pass equals the full sequence with the dropped tokens masked out;
   - `generate` runs with greedy and beam search.
6. If you can, run `examples/quickstart.py --model <id>` on a real checkpoint and put its output in
   the pull request. Say so if you did not; the README lists the two cases separately.

## Pull requests

- Keep one topic per pull request and add a line under `[Unreleased]` in `CHANGELOG.md`.
- State numbers with the model, input, hardware and command that produced them.
- Contributions are accepted under the [Apache License 2.0](LICENSE).

## Release (maintainers)

1. Set the new version in `pyproject.toml`, `CMakeLists.txt`, `python/previc/__init__.py`,
   `core/include/previc.h`, `core/src/previc.c` and `CITATION.cff`, and rename `[Unreleased]` in
   `CHANGELOG.md` to `[X.Y.Z] - YYYY-MM-DD`. Check with
   `python .github/scripts/check_release.py versions vX.Y.Z`.
2. Run the `release` workflow by hand (Actions, release, Run workflow): it builds and tests
   everything without publishing.
3. Push the tag `vX.Y.Z`. The same workflow then publishes to PyPI.
