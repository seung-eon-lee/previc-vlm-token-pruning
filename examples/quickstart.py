# SPDX-License-Identifier: Apache-2.0
"""PreViC quick start: prune the visual tokens of a video and compare with the unpruned model.

    pip install ".[hf]"                                             # from a clone of the repository
    python examples/quickstart.py                                   # bundled public-domain clip
    python examples/quickstart.py --model Qwen/Qwen3-VL-8B-Instruct --ratios 0.5 0.3 0.1
    python examples/quickstart.py --video my_clip.mp4 --question "What is the person doing?"

Prints, for the unpruned model and every retain ratio: visual tokens, prompt tokens, time to
first token (TTFT), total generation time, peak GPU memory, each with its change against the
unpruned run, and the answer.  TTFT and time include PreViC's own work (vision encoding, token
selection) and are medians over --repeats runs.  Peak memory is the most `torch` allocated on
the GPU(s) during one `generate` call, weights included; the header also prints the weights.
KV cache is the size of the cache `generate` returns (prompt plus new tokens): the memory the
pruned visual tokens no longer take in every decoder layer.
"""

from __future__ import annotations

import argparse
import statistics
import time
from pathlib import Path

import av
import numpy as np
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

import previc

DEFAULT_VIDEO = Path(__file__).resolve().parents[1] / "assets" / "wild_horses.webm"


def read_frames(path, n_frames):
    """Uniformly sample `n_frames` RGB frames; also return the metadata Qwen processors use."""

    # Two passes: count the frames, then convert only the sampled ones. Holding every decoded frame of
    # a one-minute 1080p clip would take more than 10 GB of RAM.
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        fps = float(stream.average_rate or 25)
        total = sum(1 for _ in container.decode(stream))
    if total == 0:
        raise ValueError(f"no video frames in {path}")
    idx = np.linspace(0, total - 1, n_frames).round().astype(int)
    wanted, picked = set(idx.tolist()), {}
    with av.open(str(path)) as container:
        for i, frame in enumerate(container.decode(video=0)):
            if i in wanted:
                picked[i] = _upright(frame.to_ndarray(format="rgb24"), getattr(frame, "rotation", 0))
                if len(picked) == len(wanted):
                    break
    meta = {"fps": fps, "total_num_frames": total, "frames_indices": idx.tolist(), "duration": total / fps}
    return np.stack([picked[i] for i in idx.tolist()]), meta


def _upright(image, rotation):
    """Apply a video's rotation metadata (degrees counter-clockwise; phones store portrait clips this way)."""

    return np.ascontiguousarray(np.rot90(image, k=round(rotation / 90) % 4))


def build_inputs(processor, frames, meta, question):
    messages = [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": question}]}]
    text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    if type(processor).__name__ == "VideoLlama3Processor":  # its own token compressor must be off
        return processor(text=[text], videos=[frames], video_metadata=[meta], do_sample_frames=False,
                         use_token_compression=False, return_tensors="pt")
    try:  # Qwen-style processors take frame metadata (timestamps); others ignore it or refuse it
        inputs = processor(text=[text], videos=[frames], video_metadata=[meta], do_sample_frames=False,
                           return_tensors="pt")
    except (TypeError, ValueError):
        return processor(text=[text], videos=[frames], return_tensors="pt")
    for k in ("video_metadata", "do_sample_frames"):  # repo-code processors (Qwen4) echo these back
        inputs.pop(k, None)
    return inputs


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class FirstTokenTimer:
    """A `generate` streamer that records when the first new token is ready."""

    def __init__(self):
        self.calls, self.t_first = 0, None

    def put(self, value):  # 1st call: the prompt, 2nd call: the first generated token
        self.calls += 1
        if self.calls == 2:
            _sync()
            self.t_first = time.perf_counter()

    def end(self):
        pass


def _gpu_bytes(peak):
    if not torch.cuda.is_available():
        return 0
    fn = torch.cuda.max_memory_allocated if peak else torch.cuda.memory_allocated
    return sum(fn(d) for d in range(torch.cuda.device_count()))


def _cache_bytes(cache):
    """Bytes held by the tensors of a transformers cache (KV, and conv/recurrent states if any)."""

    seen, total = set(), 0

    def visit(obj):
        nonlocal total
        if isinstance(obj, torch.Tensor):
            if obj.data_ptr() not in seen:
                seen.add(obj.data_ptr())
                total += obj.numel() * obj.element_size()
        elif isinstance(obj, (list, tuple)):
            for x in obj:
                visit(x)
        elif isinstance(obj, dict):
            for x in obj.values():
                visit(x)

    for layer in getattr(cache, "layers", None) or []:
        visit(vars(layer))
    return total


def timed_generate(model, inputs, ratio, max_new_tokens):
    """Return (output ids, TTFT s, total s, peak GPU bytes, KV-cache bytes) for one greedy call."""

    timer = FirstTokenTimer()
    _sync()
    for d in range(torch.cuda.device_count() if torch.cuda.is_available() else 0):
        torch.cuda.reset_peak_memory_stats(d)
    t0 = time.perf_counter()
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, previc_ratio=ratio,
                         streamer=timer, return_dict_in_generate=True)
    _sync()
    t1 = time.perf_counter()
    return out.sequences, timer.t_first - t0, t1 - t0, _gpu_bytes(peak=True), _cache_bytes(out.past_key_values)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct", help="Hugging Face model id or path")
    ap.add_argument("--video", default=str(DEFAULT_VIDEO))
    ap.add_argument("--question", default="Describe what happens in this video.")
    ap.add_argument("--frames", type=int, default=16, help="frames sampled from the video")
    ap.add_argument("--ratios", type=float, nargs="+", default=[0.5, 0.3, 0.1],
                    help="retain ratios to compare (fraction of visual tokens kept)")
    ap.add_argument("--max-new-tokens", type=int, default=48)
    ap.add_argument("--repeats", type=int, default=3, help="timed runs per setting (median reported)")
    ap.add_argument("--vision-chunk", type=int, default=0,
                    help="encode the video this many temporal units at a time (0: all at once); Qwen2/2.5/3-VL")
    ap.add_argument("--trust-remote-code", action="store_true",
                    help="load the processor's code from the model repo (needed by Qwen/Qwen4-35B-A3B)")
    # PreViC hyper-parameters (defaults reproduce the paper)
    ap.add_argument("--n-anchors", type=int, default=2)
    ap.add_argument("--anchor-share", type=float, default=0.3)
    ap.add_argument("--knn", type=int, default=4)
    ap.add_argument("--min-keep-per-frame", type=int, default=4)
    ap.add_argument("--budget-mode", choices=["paper", "exact"], default="paper")
    args = ap.parse_args()

    cfg = previc.PreViCConfig(n_anchors=args.n_anchors, anchor_share=args.anchor_share, knn=args.knn,
                              min_keep_per_frame=args.min_keep_per_frame, budget_mode=args.budget_mode)
    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16, device_map="auto")
    # processor= is only needed by families that mark video frames in text (InternVL, SmolVLM2)
    model = previc.hf.wrap(model, retain_ratio=args.ratios[0], config=cfg, processor=processor)
    if args.vision_chunk > 0:  # bounds the vision encoder's memory, pruned or not
        previc.hf.chunk_vision(model, args.vision_chunk)

    frames, meta = read_frames(args.video, args.frames)
    inputs = build_inputs(processor, frames, meta, args.question).to(model.device)
    n_prompt = inputs["input_ids"].shape[1]
    print(f"model : {args.model}")
    print(f"video : {Path(args.video).name}, {args.frames} frames {frames.shape[2]}x{frames.shape[1]}")
    print(f"PreViC: {cfg}")
    print(f"GPU   : {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}, "
          f"weights {_gpu_bytes(peak=False) / 1e9:.2f} GB\n")

    for ratio in (None, args.ratios[0]):  # warm-up (CUDA kernels, caches) for both paths
        model.generate(**inputs, max_new_tokens=2, do_sample=False, previc_ratio=ratio)
    rows, visual_before = [], None
    for ratio in [None, *args.ratios]:
        ttfts, totals, peaks = [], [], []
        for _ in range(max(1, args.repeats)):
            out, ttft, total, peak, kv = timed_generate(model, inputs, ratio, args.max_new_tokens)
            ttfts.append(ttft)
            totals.append(total)
            peaks.append(peak)
        rep = model.previc_last_report
        answer = processor.batch_decode(out[:, n_prompt:], skip_special_tokens=True)[0].strip()
        if rep is not None:
            visual_before = rep.visual_tokens_before
        rows.append(["unpruned" if ratio is None else f"PreViC r={ratio}",
                     None if rep is None else rep.visual_tokens_after,
                     n_prompt if rep is None else rep.pruned_length,
                     statistics.median(ttfts), statistics.median(totals), max(peaks) / 1e9, kv / 1e9, answer])
    rows[0][1] = visual_before  # the unpruned visual count comes from a pruned run's report

    _, _, _, ttft0, sec0, mem0, kv0, _ = rows[0]
    rel = lambda new, old: f"{100 * (new - old) / old:+.1f}%" if old else "-"
    print(f"{'setting':<14}{'visual tokens':>14}{'prompt tokens':>15}{'TTFT (s)':>10}{'change':>8}"
          f"{'time (s)':>10}{'change':>8}{'peak mem (GB)':>15}{'change':>16}"
          f"{'KV cache (GB)':>15}{'change':>17}")
    for i, (name, vis, prompt, ttft, sec, mem, kv, _) in enumerate(rows):
        pct = (lambda new, old: "-") if i == 0 else rel
        print(f"{name:<14}{vis if vis is not None else '-':>14}{prompt:>15}"
              f"{ttft:>10.3f}{pct(ttft, ttft0):>8}{sec:>10.2f}{pct(sec, sec0):>8}"
              f"{mem:>15.2f}{(f'{mem - mem0:+.2f} GB {pct(mem, mem0)}' if i else '-'):>16}"
              f"{kv:>15.3f}{(f'{kv - kv0:+.3f} GB {pct(kv, kv0)}' if i else '-'):>17}")
    print(f"(median time of {max(1, args.repeats)} runs, highest peak memory; {args.max_new_tokens} new tokens, "
          "greedy; changes are against the unpruned run)\n")
    for name, *_, answer in rows:
        print(f"[{name}] {answer}")


if __name__ == "__main__":
    main()
