# SPDX-License-Identifier: Apache-2.0
"""Answer a question about a video with PreViC token pruning.

    python examples/hf_video_generate.py --model Qwen/Qwen2.5-VL-7B-Instruct --video clip.mp4 --ratio 0.3

Needs: pip install "previc[hf]" av
"""

import argparse
import time

import av
import numpy as np
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

import previc


def read_frames(path, n):
    with av.open(path) as container:
        stream = container.streams.video[0]
        frames = [f.to_ndarray(format="rgb24") for f in container.decode(stream)]
        fps = float(stream.average_rate or 25)
    idx = np.linspace(0, len(frames) - 1, n).round().astype(int)
    meta = {"fps": fps, "total_num_frames": len(frames), "frames_indices": idx.tolist(),
            "duration": len(frames) / fps}
    return np.stack([frames[i] for i in idx]), meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--video", required=True)
    ap.add_argument("--question", default="Describe what happens in this video in one sentence.")
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--ratio", type=float, default=0.3)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    args = ap.parse_args()

    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16, device_map="auto")
    model = previc.hf.wrap(model, retain_ratio=args.ratio)

    frames, meta = read_frames(args.video, args.frames)
    messages = [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": args.question}]}]
    text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    inputs = processor(text=[text], videos=[frames], video_metadata=[meta], do_sample_frames=False,
                       return_tensors="pt").to(model.device)
    n_prompt = inputs["input_ids"].shape[1]

    for ratio in (None, args.ratio):  # None = unpruned baseline
        t0 = time.perf_counter()
        out = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False, previc_ratio=ratio)
        dt = time.perf_counter() - t0
        rep = model.previc_last_report
        label = "unpruned" if ratio is None else f"PreViC r={ratio}"
        tokens = n_prompt if rep is None else rep.pruned_length
        answer = processor.batch_decode(out[:, n_prompt:], skip_special_tokens=True)[0]
        print(f"[{label}] prompt tokens {tokens}, {dt:.2f}s\n  {answer}")


if __name__ == "__main__":
    main()
