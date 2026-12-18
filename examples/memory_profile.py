# SPDX-License-Identifier: Apache-2.0
"""Where does GPU memory peak during one `generate` call?  Per-module peak memory, with and without
PreViC (model on one GPU).

Hooks the sub-modules of the vision tower and of the language model (each block's attention, MLP,
norms; patch embedding; merger; lm_head).  Every hook closes a "segment": the highest allocation
reached since the previous hook is charged to that segment, then the peak counter is reset.  Work
done outside any hooked module (PreViC token selection, embedding merge, RoPE index, sampling) is
charged to "(between A and B)".  Phases: vision (vision tower), prefill (first language-model
call), decode (later calls).

Reported per segment, in GB above the model weights:
  live  = memory held when the segment starts (inputs, encoder outputs, KV cache, ...)
  peak  = highest memory during the segment
  extra = peak - live (temporary buffers the segment itself allocates)

    python examples/memory_profile.py --model Qwen/Qwen2.5-VL-7B-Instruct --ratios 0.5 0.3 0.1
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

import previc

GB = 1e9


def _norm(name: str) -> str:
    return re.sub(r"\.\d+\.", ".*.", name)


class Tracker:
    def __init__(self, base_bytes: int):
        self.base = base_bytes
        self.rows: dict[tuple[str, str], dict] = {}
        self.order: list[tuple[str, str]] = []
        self.phase, self.prev, self.lm_calls = "setup", "start", 0
        self.seg_live = torch.cuda.memory_allocated()

    def reset_run(self):
        self.rows.clear()
        self.order.clear()
        self.phase, self.prev, self.lm_calls = "setup", "start", 0
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        self.seg_live = torch.cuda.memory_allocated()

    def close(self, label: str):
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated()
        key = (self.phase, label)
        if key not in self.rows:
            self.rows[key] = {"calls": 0, "peak": 0, "live": 0}
            self.order.append(key)
        r = self.rows[key]
        r["calls"] += 1
        if peak > r["peak"]:
            r["peak"], r["live"] = peak, self.seg_live
        torch.cuda.reset_peak_memory_stats()
        self.seg_live = torch.cuda.memory_allocated()

    def gap(self, nxt: str):
        self.close(f"(between {self.prev} and {nxt})")

    def table(self):
        out = []
        for key in self.order:
            r = self.rows[key]
            out.append({"phase": key[0], "segment": key[1], "calls": r["calls"],
                        "live_gb": (r["live"] - self.base) / GB, "peak_gb": (r["peak"] - self.base) / GB,
                        "extra_gb": (r["peak"] - r["live"]) / GB})
        return out


def _find(model, paths):
    for p in paths:
        m = model
        try:
            for part in p.split("."):
                m = getattr(m, part)
        except AttributeError:
            continue
        return p, m
    raise SystemExit(f"none of {paths} found")


def install(model, tr: Tracker):
    vis_name, vis = _find(model, ["model.visual", "model.vision_tower", "visual", "vision_tower"])
    lm_name, lm = _find(model, ["model.language_model", "language_model"])
    head_name, head = _find(model, ["lm_head"])
    vis_name, lm_name = vis_name.split(".")[-1], lm_name.split(".")[-1]

    def leaf_hooks(root, prefix):
        for cname, child in root.named_children():
            if isinstance(child, torch.nn.ModuleList):
                for blk in child:
                    for gname, g in blk.named_children():
                        yield f"{prefix}.{cname}.*.{gname}", g
            else:
                yield f"{prefix}.{cname}", child

    def phase_pre(phase_fn, label):
        def hook(mod, args, kwargs=None):
            tr.gap(label)
            tr.phase = phase_fn()
            tr.prev = f"{label} start"
        return hook

    def lm_phase():
        tr.lm_calls += 1
        return "prefill" if tr.lm_calls == 1 else "decode"

    vis.register_forward_pre_hook(phase_pre(lambda: "vision", vis_name))
    lm.register_forward_pre_hook(phase_pre(lm_phase, lm_name))

    def pre(label):
        def hook(mod, args):
            tr.gap(label)
        return hook

    def post(label):
        def hook(mod, args, out):
            tr.close(label)
            tr.prev = label
        return hook

    for label, m in [*leaf_hooks(vis, vis_name), *leaf_hooks(lm, lm_name), ("lm_head", head)]:
        m.register_forward_pre_hook(pre(label))
        m.register_forward_hook(post(label))


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from quickstart import DEFAULT_VIDEO, build_inputs, read_frames

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--video", default=str(DEFAULT_VIDEO))
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--ratios", type=float, nargs="+", default=[0.3])
    ap.add_argument("--max-new-tokens", type=int, default=48)
    ap.add_argument("--top", type=int, default=12)
    ap.add_argument("--out", help="optional JSON file with every segment")
    args = ap.parse_args()

    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda:0")
    model = previc.hf.wrap(model, retain_ratio=args.ratios[0], processor=processor)
    frames, meta = read_frames(args.video, args.frames)
    inputs = build_inputs(processor, frames, meta, "Describe what happens in this video.").to(model.device)
    for r in (None, args.ratios[0]):  # warm-up
        model.generate(**inputs, max_new_tokens=2, do_sample=False, previc_ratio=r)

    torch.cuda.synchronize()
    weights = torch.cuda.memory_allocated()
    inp_bytes = sum(v.numel() * v.element_size() for v in inputs.values() if torch.is_tensor(v))
    tr = Tracker(weights)
    install(model, tr)
    print(f"model {args.model}  GPU {torch.cuda.get_device_name(0)}")
    print(f"weights+inputs resident before generate: {weights / GB:.2f} GB (inputs {inp_bytes / GB:.3f} GB); "
          "all numbers below are GB above that\n")
    result = {"model": args.model, "gpu": torch.cuda.get_device_name(0), "resident_gb": weights / GB,
              "inputs_gb": inp_bytes / GB, "runs": {}}
    for r in (None, *args.ratios):
        tr.reset_run()
        model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False, previc_ratio=r)
        tr.close("(after the last module, until generate returns)")
        rows = tr.table()
        name = "unpruned" if r is None else f"PreViC r={r}"
        result["runs"][name] = rows
        overall = max(rows, key=lambda x: x["peak_gb"])
        print(f"=== {name}: overall peak {overall['peak_gb']:.3f} GB in [{overall['phase']}] {overall['segment']}")
        print(f"{'phase':<8}{'phase peak':>11}  at segment")
        for ph in ("setup", "vision", "prefill", "decode"):
            sub = [x for x in rows if x["phase"] == ph]
            if sub:
                m = max(sub, key=lambda x: x["peak_gb"])
                print(f"{ph:<8}{m['peak_gb']:>11.3f}  {m['segment']} (live {m['live_gb']:.3f} + extra {m['extra_gb']:.3f})")
        print(f"\ntop {args.top} segments by peak:")
        print(f"{'phase':<8}{'segment':<64}{'calls':>6}{'live':>8}{'extra':>8}{'peak':>8}")
        for x in sorted(rows, key=lambda x: -x["peak_gb"])[: args.top]:
            print(f"{x['phase']:<8}{x['segment'][:63]:<64}{x['calls']:>6}{x['live_gb']:>8.3f}{x['extra_gb']:>8.3f}"
                  f"{x['peak_gb']:>8.3f}")
        print()
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
