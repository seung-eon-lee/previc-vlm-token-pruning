# SPDX-License-Identifier: Apache-2.0
"""Where does GPU memory peak during one `generate` call?  Peak memory per stage and per module, with and
without PreViC (model on one GPU).

Hooks the sub-modules of the vision tower and of the language model (each block's attention, MLP,
norms; patch embedding; merger; lm_head).  Every hook closes a "segment": the highest allocation
reached since the previous hook is charged to that segment, then the peak counter is reset.
Stages:
  vision        the vision tower (all frames)
  select+merge  from the end of the vision tower to the language model: PreViC token selection
                (pruned runs), placeholder merge, RoPE index
  prefill       first language-model call (the whole prompt)
  decode        later language-model calls (one new token each)

Reported in GB above the model weights and inputs:
  live  = memory held when the segment starts (inputs, encoder outputs, KV cache, ...)
  peak  = highest memory during the segment
  extra = peak - live (temporary buffers the segment itself allocates)

--vision-chunk N runs the vision tower N temporal units (2 frames each for Qwen) at a time, in every
run, pruned or not (`previc.hf.chunk_vision`).  For Qwen2-VL / Qwen2.5-VL / Qwen3-VL this is the same
computation, since their vision attention never crosses temporal units; the script prints how far
the features move on your inputs (bf16 rounding).

    python examples/memory_profile.py --model Qwen/Qwen2.5-VL-7B-Instruct --ratios 0.5 0.3 0.1
    python examples/memory_profile.py --model Qwen/Qwen2.5-VL-7B-Instruct --frames 64 --vision-chunk 1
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

    def vis_post(mod, args, out):
        tr.gap(f"{vis_name} end")
        tr.phase = "select+merge"
        tr.prev = f"{vis_name} end"

    vis.register_forward_pre_hook(phase_pre(lambda: "vision", vis_name))
    vis.register_forward_hook(vis_post)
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


def stage_peaks(rows):
    """Peak (GB above weights+inputs) of each stage and of the whole call."""

    out = {}
    for st in ("vision", "select+merge", "prefill", "decode"):
        sub = [x["peak_gb"] for x in rows if x["phase"] == st]
        out[st] = max(sub) if sub else None
    out["whole call"] = max(x["peak_gb"] for x in rows)
    return out


def _cache_gb(cache):
    seen, total = set(), 0
    for layer in getattr(cache, "layers", None) or []:
        for v in vars(layer).values():
            for t in (v if isinstance(v, (list, tuple)) else [v]):
                if torch.is_tensor(t) and t.data_ptr() not in seen:
                    seen.add(t.data_ptr())
                    total += t.numel() * t.element_size()
    return total / GB


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from quickstart import DEFAULT_VIDEO, build_inputs, read_frames

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--video", default=str(DEFAULT_VIDEO))
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--ratios", type=float, nargs="+", default=[0.3])
    ap.add_argument("--max-new-tokens", type=int, default=48)
    ap.add_argument("--top", type=int, default=12, help="segments listed per run (0: stage table only)")
    ap.add_argument("--vision-chunk", type=int, default=0,
                    help="temporal units per vision-tower call (0: all at once, the transformers default)")
    ap.add_argument("--out", help="optional JSON file with every segment")
    args = ap.parse_args()

    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda:0")
    model = previc.hf.wrap(model, retain_ratio=args.ratios[0], processor=processor)
    frames, meta = read_frames(args.video, args.frames)
    inputs = build_inputs(processor, frames, meta, "Describe what happens in this video.").to(model.device)
    chunk_check = None
    if args.vision_chunk > 0:
        _, vis = _find(model, ["model.visual", "visual"])
        pix = inputs["pixel_values_videos"].to(vis.dtype)
        with torch.no_grad():
            ref = vis(pix, grid_thw=inputs["video_grid_thw"]).pooler_output
            previc.hf.chunk_vision(model, args.vision_chunk)
            got = vis(pix, grid_thw=inputs["video_grid_thw"]).pooler_output
        cos = torch.nn.functional.cosine_similarity(ref.float(), got.float(), dim=-1)
        chunk_check = {"max_abs_diff": float((ref.float() - got.float()).abs().max()),
                       "mean_abs_diff": float((ref.float() - got.float()).abs().mean()),
                       "ref_mean_abs": float(ref.float().abs().mean()),
                       "token_cos_mean": float(cos.mean()), "token_cos_min": float(cos.min())}
        del ref, got, pix
        torch.cuda.empty_cache()
        print(f"vision chunk check ({args.vision_chunk} temporal unit(s) per call vs all at once): {chunk_check}")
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
              "inputs_gb": inp_bytes / GB, "frames": args.frames, "vision_chunk": args.vision_chunk,
              "chunk_check": chunk_check, "runs": {}, "stages": {}, "kv_cache_gb": {}, "prompt_tokens": {},
              "answers": {}}
    n_prompt = inputs["input_ids"].shape[1]
    for r in (None, *args.ratios):
        tr.reset_run()
        out = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False, previc_ratio=r,
                             return_dict_in_generate=True)
        tr.close("(after the last module, until generate returns)")
        rows = tr.table()
        name = "unpruned" if r is None else f"PreViC r={r}"
        rep = model.previc_last_report
        result["runs"][name] = rows
        result["stages"][name] = stage_peaks(rows)
        result["kv_cache_gb"][name] = _cache_gb(out.past_key_values)
        result["prompt_tokens"][name] = n_prompt if rep is None else rep.pruned_length
        result["answers"][name] = processor.batch_decode(out.sequences[:, n_prompt:], skip_special_tokens=True)[0]
        del out
        if args.top <= 0:
            continue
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
    names = list(result["stages"])
    base = result["stages"][names[0]]
    print(f"peak memory by stage, GB above weights+inputs ({args.frames} frames, "
          f"vision chunk {args.vision_chunk or 'off'}); change against unpruned")
    print(f"{'stage':<14}" + "".join(f"{n:>24}" for n in names))
    for st in (*base, "KV cache (end)"):
        cells = []
        for n in names:
            v = result["kv_cache_gb"][n] if st == "KV cache (end)" else result["stages"][n][st]
            b0 = result["kv_cache_gb"][names[0]] if st == "KV cache (end)" else base[st]
            if v is None:
                cells.append("-")
            elif n == names[0] or not b0:
                cells.append(f"{v:.3f}")
            else:
                cells.append(f"{v:.3f} ({v - b0:+.3f}, {100 * (v - b0) / b0:+.0f}%)")
        print(f"{st:<14}" + "".join(f"{c:>24}" for c in cells))
    print(f"{'prompt tokens':<14}" + "".join(f"{result['prompt_tokens'][n]:>24}" for n in names))
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
