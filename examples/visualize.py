# SPDX-License-Identifier: Apache-2.0
"""Show which visual tokens PreViC keeps, drawn on the video itself.

    pip install ".[hf]"     # from a clone of the repository
    python examples/visualize.py                                    # -> previc_kept_tokens.png
    python examples/visualize.py --video assets/elk_trail_camera.webm --frames 32 --animation kept.webp
    python examples/visualize.py --video my_clip.mp4 --model Qwen/Qwen3-VL-2B-Instruct

--animation also writes the kept tokens over time (.webp or .gif).  The model's own vision encoder runs on the sampled frames, PreViC picks the tokens, and every
token is drawn at the image area it was made from: kept tokens show the frame, dropped tokens are
dimmed.  For the Qwen families one token covers a 2x2 block of patches in one temporal unit, i.e.
the same area in two consecutive sampled frames; the figure shows the first frame of each unit.
The language model is not run.

The drawing shows a token's position, not everything it encodes: the vision encoder's attention
also mixes in information from other positions.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

THEMES = {
    "dark": {"bg": (13, 17, 23), "text": (240, 246, 252), "muted": (158, 167, 179), "mark": (255, 196, 61)},
    "light": {"bg": (255, 255, 255), "text": (31, 35, 40), "muted": (89, 99, 110), "mark": (154, 103, 0)},
}


# ---- token <-> pixel mapping (numpy only) --------------------------------------------------------


def token_grid(model, inputs, selection) -> tuple[int, int, int]:
    """``(rows, cols, frames_per_unit)`` of the first video's visual tokens.

    Qwen: patches are merged ``spatial_merge_size`` x ``spatial_merge_size`` and
    ``temporal_patch_size`` frames share one token.  LLaVA-OneVision and InternVL resize every
    frame to a square and use one square token grid per frame.
    """

    if inputs.get("video_grid_thw") is not None:
        vision = model.config.vision_config
        t, h, w = inputs["video_grid_thw"][0].tolist()
        m = int(vision.spatial_merge_size)
        grid = (h // m, w // m, int(vision.temporal_patch_size))
    elif model.config.model_type in ("llava_onevision", "internvl"):
        side = math.isqrt(selection.tokens_per_frame)
        t, grid = selection.n_frames, (side, side, 1)
    else:  # e.g. LLaVA-NeXT-Video center-crops the frame, so the grid does not cover all of it
        raise NotImplementedError(f"no token-to-pixel mapping for model_type={model.config.model_type!r}")
    if (t, grid[0] * grid[1]) != (selection.n_frames, selection.tokens_per_frame):
        raise RuntimeError(f"grid {t}x{grid[0]}x{grid[1]} does not match the selection "
                           f"{selection.n_frames}x{selection.tokens_per_frame}")
    return grid


def kept_masks(selection, rows: int, cols: int) -> np.ndarray:
    """Boolean ``[units, rows, cols]`` array, True where the token was kept."""

    idx = selection.indices
    idx = idx.cpu().numpy() if hasattr(idx, "cpu") else np.asarray(idx)
    mask = np.zeros(selection.n_frames * selection.tokens_per_frame, dtype=bool)
    mask[idx] = True
    return mask.reshape(selection.n_frames, rows, cols)


def dim_dropped(frame: np.ndarray, mask: np.ndarray, background=(13, 17, 23), strength: float = 0.7) -> np.ndarray:
    """Blend the areas of dropped tokens towards ``background``.

    ``frame`` is ``[H, W, 3]`` uint8 at any size that shows the whole input frame; ``mask`` is one
    ``[rows, cols]`` unit of :func:`kept_masks`.
    """

    height, width = frame.shape[:2]
    rows, cols = mask.shape
    keep = mask[np.arange(height) * rows // height][:, np.arange(width) * cols // width]
    gray = frame.mean(axis=-1, keepdims=True)
    dropped = gray * (1 - strength) + np.asarray(background, dtype=np.float32) * strength
    return np.where(keep[..., None], frame, dropped.round()).astype(np.uint8)


# ---- running PreViC ------------------------------------------------------------------------------


def select_tokens(model, inputs, ratios, config=None, processor=None) -> dict:
    """PreViC's :class:`previc.Selection` of the first video for every ratio (no text generation)."""

    from previc import hf

    out = {}
    for r in ratios:
        _, report = hf.prune_inputs(model, inputs, r, config, processor=processor)
        if not report.selections.get("video"):
            raise ValueError("no prunable video in the inputs")
        out[r] = report.selections["video"][0]
    return out


# ---- drawing -------------------------------------------------------------------------------------


def _font(size):
    from PIL import ImageFont

    return ImageFont.load_default(size=size)  # the font bundled with Pillow (>= 10.1)


def _resize(frame, width):
    from PIL import Image

    height = round(width * frame.shape[0] / frame.shape[1])
    return np.asarray(Image.fromarray(frame).resize((width, height), Image.LANCZOS))


def _shown_units(selection, n):
    """``n`` units spread over the video, always including the anchor units."""

    total = selection.n_frames
    n = min(n, total)
    anchors = [a for a in selection.anchor_frames if a < total][:n]
    units = set(np.linspace(0, total - 1, n).round().astype(int).tolist())
    for a in anchors:
        if a not in units:  # replace the closest non-anchor unit
            units.remove(min((u for u in units if u not in anchors), key=lambda u: abs(u - a)))
            units.add(a)
    return sorted(units)


def draw_figure(frames, meta, selections, grid, columns=4, width=1200, theme="dark"):
    """Sampled frames on top, one row per ratio below with the dropped tokens dimmed."""

    from PIL import Image, ImageDraw

    colors = THEMES[theme]
    rows, cols, per_unit = grid
    first = next(iter(selections.values()))
    units = _shown_units(first, columns)
    s = width / 1200
    pad, gap, label_w = round(20 * s), round(8 * s), round(168 * s)
    cell_w = (width - 2 * pad - label_w - gap * (len(units) - 1)) // len(units)
    shown = [_resize(frames[u * per_unit], cell_w) for u in units]
    cell_h = shown[0].shape[0]
    head_h, foot_h = round(34 * s), round(38 * s)
    height = pad + head_h + (cell_h + gap) * (1 + len(selections)) + foot_h
    canvas = Image.new("RGB", (width, height), colors["bg"])
    draw = ImageDraw.Draw(canvas)
    big, mid, small = _font(round(27 * s)), _font(round(20 * s)), _font(round(17 * s))

    def x_of(i):
        return pad + label_w + i * (cell_w + gap)

    for i, u in enumerate(units):
        seconds = meta["frames_indices"][u * per_unit] / meta["fps"]
        anchor = u in first.anchor_frames
        draw.text((x_of(i), pad + head_h // 2 - round(4 * s)), f"{seconds:.1f} s" + ("  (anchor)" if anchor else ""),
                  font=mid, fill=colors["mark"] if anchor else colors["text"], anchor="lm")
    y = pad + head_h
    lines = [("Input", first.input_tokens, None)]
    lines += [(f"r = {r:g}", sel.realized_tokens, kept_masks(sel, rows, cols)) for r, sel in selections.items()]
    for name, count, masks in lines:
        mid_y = y + cell_h // 2
        draw.text((pad, mid_y - round(14 * s)), name, font=big, fill=colors["text"], anchor="lm")
        draw.text((pad, mid_y + round(14 * s)), f"{count:,} tokens", font=mid, fill=colors["muted"], anchor="lm")
        for i, u in enumerate(units):
            tile = shown[i] if masks is None else dim_dropped(shown[i], masks[u], colors["bg"])
            canvas.paste(Image.fromarray(tile), (x_of(i), y))
        y += cell_h + gap
    share = f"{per_unit} frames share one token grid" if per_unit > 1 else "one token grid per frame"
    draw.text((pad, y + foot_h // 2 - round(6 * s)),
              f"Each square is one visual token ({cols} x {rows} per grid, {share}). Dropped tokens are dimmed. "
              f"{len(units)} of {first.n_frames} grids shown.",
              font=small, fill=colors["muted"], anchor="lm")
    return canvas


def draw_animation(frames, selections, grid, width=900, theme="dark"):
    """One image per sampled frame: the input and the kept tokens of every ratio, side by side."""

    from PIL import Image, ImageDraw

    colors = THEMES[theme]
    rows, cols, per_unit = grid
    s = width / 900
    gap, head = round(8 * s), round(32 * s)
    cell_w = (width - 3 * gap) // 2
    font = _font(round(20 * s))
    first = next(iter(selections.values()))
    panels = [(f"Input: {first.input_tokens:,} tokens", None)]
    panels += [(f"PreViC r = {r:g}: {sel.realized_tokens:,} tokens", kept_masks(sel, rows, cols))
               for r, sel in selections.items()]
    out = []
    for f, frame in enumerate(frames):
        small = _resize(frame, cell_w)
        cell_h = small.shape[0]
        canvas = Image.new("RGB", (width, gap + (head + cell_h + gap) * math.ceil(len(panels) / 2)), colors["bg"])
        draw = ImageDraw.Draw(canvas)
        for i, (title, masks) in enumerate(panels):
            x, y = gap + (i % 2) * (cell_w + gap), gap + (i // 2) * (head + cell_h + gap)
            draw.text((x + round(2 * s), y + head // 2), title, font=font, fill=colors["text"], anchor="lm")
            tile = small if masks is None else dim_dropped(small, masks[f // per_unit], colors["bg"])
            canvas.paste(Image.fromarray(tile), (x, y + head))
        out.append(canvas)
    return out


def save_figure(image, path, colors=256):
    """Save; PNGs get an adaptive palette, which keeps photo content small."""

    from PIL import Image

    if Path(path).suffix.lower() == ".png" and colors:
        image = image.quantize(colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.FLOYDSTEINBERG)
    image.save(path, optimize=True)


def save_animation(images, path, fps=5.0, quality=60):
    duration = round(1000 / fps)
    if Path(path).suffix.lower() == ".gif":
        images = [im.quantize(128) for im in images]
        images[0].save(path, save_all=True, append_images=images[1:], duration=duration, loop=0, optimize=True)
    else:
        images[0].save(path, save_all=True, append_images=images[1:], duration=duration, loop=0,
                       quality=quality, method=6)


def main():
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    import previc
    from quickstart import DEFAULT_VIDEO, build_inputs, read_frames

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct", help="Hugging Face model id or path")
    ap.add_argument("--video", default=str(DEFAULT_VIDEO))
    ap.add_argument("--frames", type=int, default=16, help="frames sampled from the video")
    ap.add_argument("--ratios", type=float, nargs="+", default=[0.5, 0.3, 0.1], help="retain ratios to draw")
    ap.add_argument("--output", default="previc_kept_tokens.png", help="figure to write")
    ap.add_argument("--animation", default=None, help="also write an animation (.webp or .gif)")
    ap.add_argument("--columns", type=int, default=4, help="frames shown in the figure")
    ap.add_argument("--width", type=int, default=1200, help="figure width in pixels")
    ap.add_argument("--animation-width", type=int, default=720)
    ap.add_argument("--fps", type=float, default=5.0, help="animation speed in sampled frames per second")
    ap.add_argument("--theme", choices=sorted(THEMES), default="dark")
    args = ap.parse_args()

    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16, device_map="auto")
    frames, meta = read_frames(args.video, args.frames)
    # any text will do: the visual tokens do not depend on the question
    inputs = build_inputs(processor, frames, meta, "Describe the video.").to(model.device)

    selections = select_tokens(model, inputs, args.ratios, previc.PreViCConfig(), processor)
    grid = token_grid(model, inputs, next(iter(selections.values())))
    for r, sel in selections.items():
        print(f"r={r:g}: {sel.input_tokens} -> {sel.realized_tokens} visual tokens, "
              f"anchor units {list(sel.anchor_frames)}, kept per unit {list(sel.kept_per_frame)}")
    save_figure(draw_figure(frames, meta, selections, grid, args.columns, args.width, args.theme), args.output)
    print("wrote", args.output)
    if args.animation:
        save_animation(draw_animation(frames, selections, grid, args.animation_width, args.theme),
                       args.animation, args.fps)
        print("wrote", args.animation)


if __name__ == "__main__":
    main()
