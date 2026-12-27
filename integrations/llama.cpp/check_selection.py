"""Compare the indices kept inside llama.cpp with previc.select on the same embeddings.

    previc-mtmd-example ... -r 0.5,0.3 --dump DIR
    python check_selection.py DIR
"""
import json
import pathlib
import sys

import numpy as np

import previc

dumps = sorted(pathlib.Path(sys.argv[1]).glob("*.json"))
if not dumps:
    sys.exit(f"no dumps in {sys.argv[1]}")
bad = 0
for path in dumps:
    m = json.loads(path.read_text())
    base = str(path)[: -len(".json")]
    feats = np.fromfile(base + ".feats.f32", np.float32).reshape(m["n_frames"], m["n_tok"], m["row_stride"])
    kept = np.fromfile(base + ".keep.i32", np.int32)
    cfg = previc.PreViCConfig(budget_mode=m["budget_mode"])
    for backend in ("torch", "native"):  # torch is the reference implementation
        ref = previc.select(feats[:, :, : m["n_dim"]].copy(), m["retain_ratio"], config=cfg, backend=backend)
        ref = np.asarray(ref.indices)
        same = np.array_equal(ref, kept)
        bad += not same
        print(f"{path.stem} [{m['n_frames']}, {m['n_tok']}, {m['n_dim']}]: llama.cpp kept {len(kept)}, "
              f"previc.select({backend}) {len(ref)}, "
              f"{'identical' if same else 'DIFFERENT: %d indices not shared' % len(np.setxor1d(ref, kept))}")
sys.exit(1 if bad else 0)
