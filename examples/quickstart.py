# SPDX-License-Identifier: Apache-2.0
"""PreViC quick start: prune the visual tokens of a video and compare with the unpruned model.

    pip install "previc[hf]" av
    python examples/quickstart.py                                   # bundled public-domain clip
    python examples/quickstart.py --model Qwen/Qwen3-VL-8B-Instruct --ratios 0.5 0.3 0.1
    python examples/quickstart.py --video my_clip.mp4 --question "What is the person doing?"

Prints, for the unpruned model and every retain ratio: visual tokens, prompt tokens, time to
generate, and the answer.
"""

from __future__ import annotations

import argparse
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

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        frames = [f.to_ndarray(format="rgb24") for f in container.decode(stream)]
        fps = float(stream.average_rate or 25)
    idx = np.linspace(0, len(frames) - 1, n_frames).round().astype(int)
    meta = {"fps": fps, "total_num_frames": len(frames), "frames_indices": idx.tolist(),
            "duration": len(frames) / fps}
    return np.stack([frames[i] for i in idx]), meta


def build_inputs(processor, frames, meta, question):
    messages = [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": question}]}]
    text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    try:  # Qwen-style processors take frame metadata (timestamps); others ignore it or refuse it
        return processor(text=[text], videos=[frames], video_metadata=[meta], do_sample_frames=False,
                         return_tensors="pt")
    except (TypeError, ValueError):
        return processor(text=[text], videos=[frames], return_tensors="pt")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct", help="Hugging Face model id or path")
    ap.add_argument("--video", default=str(DEFAULT_VIDEO))
    ap.add_argument("--question", default="Describe what happens in this video.")
    ap.add_argument("--frames", type=int, default=16, help="frames sampled from the video")
    ap.add_argument("--ratios", type=float, nargs="+", default=[0.5, 0.3, 0.1],
                    help="retain ratios to compare (fraction of visual tokens kept)")
    ap.add_argument("--max-new-tokens", type=int, default=48)
    # PreViC hyper-parameters (defaults reproduce the paper)
    ap.add_argument("--n-anchors", type=int, default=2)
    ap.add_argument("--anchor-share", type=float, default=0.3)
    ap.add_argument("--knn", type=int, default=4)
    ap.add_argument("--min-keep-per-frame", type=int, default=4)
    ap.add_argument("--budget-mode", choices=["paper", "exact"], default="paper")
    args = ap.parse_args()

    cfg = previc.PreViCConfig(n_anchors=args.n_anchors, anchor_share=args.anchor_share, knn=args.knn,
                              min_keep_per_frame=args.min_keep_per_frame, budget_mode=args.budget_mode)
    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16, device_map="auto")
    model = previc.hf.wrap(model, retain_ratio=args.ratios[0], config=cfg)

    frames, meta = read_frames(args.video, args.frames)
    inputs = build_inputs(processor, frames, meta, args.question).to(model.device)
    n_prompt = inputs["input_ids"].shape[1]
    print(f"model : {args.model}")
    print(f"video : {Path(args.video).name}, {args.frames} frames {frames.shape[2]}x{frames.shape[1]}")
    print(f"PreViC: {cfg}\n")

    model.generate(**inputs, max_new_tokens=1, previc_ratio=None)  # warm-up (CUDA kernels, caches)
    rows = []
    for ratio in [None, *args.ratios]:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False, previc_ratio=ratio)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        seconds = time.perf_counter() - t0
        rep = model.previc_last_report
        answer = processor.batch_decode(out[:, n_prompt:], skip_special_tokens=True)[0].strip()
        if rep is None:
            visual = int((inputs["input_ids"] == previc.hf.get_adapter(model).token_id(model, "video")).sum())
            rows.append(("unpruned", visual, n_prompt, seconds, answer))
        else:
            rows.append((f"PreViC r={ratio}", rep.visual_tokens_after, rep.pruned_length, seconds, answer))

    print(f"{'setting':<14}{'visual tokens':>14}{'prompt tokens':>15}{'time (s)':>10}")
    for name, vis, prompt, sec, _ in rows:
        print(f"{name:<14}{vis:>14}{prompt:>15}{sec:>10.2f}")
    print()
    for name, _, _, _, answer in rows:
        print(f"[{name}] {answer}")


if __name__ == "__main__":
    main()
