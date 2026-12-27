# Assets

## wild_horses.webm

Demo clip used by `examples/quickstart.py`.

| | |
|---|---|
| Source | [Saylor Creek Wild Horse Herd (55396299046).webm](https://commons.wikimedia.org/wiki/File:Saylor_Creek_Wild_Horse_Herd_(55396299046).webm), Wikimedia Commons |
| Author | U.S. Bureau of Land Management (BLM Idaho) |
| License | **Public domain** (work of the U.S. federal government) |
| Original | 22.6 s, 1920x1080, VP9; sha1 `c51779b185062d2e7e4a2a937ea2ec11b7fe70dc` |
| This copy | downscaled to 640x360, 10 fps, VP9, no audio |

The public-domain status covers the footage itself; no endorsement by the BLM is implied.

## elk_trail_camera.webm

Demo clip with a fixed camera, used for the kept-token pictures below and in
`examples/previc_quickstart.ipynb`.

| | |
|---|---|
| Source | [Elk at National Elk Refuge.webm](https://commons.wikimedia.org/wiki/File:Elk_at_National_Elk_Refuge.webm), Wikimedia Commons |
| Author | Kari Cieszkiewicz / U.S. Fish and Wildlife Service (USFWS Mountain-Prairie) |
| License | **Public domain** (as marked on Wikimedia Commons) |
| Original | 10.0 s, 1728x1296; sha1 `1c1ddac06b1c72e702cd518eafa9ea9f3f733fe4` |
| This copy | the camera's timestamp strip at the bottom cropped off, downscaled to 640x450, 10 fps, VP9, no audio |

No endorsement by the USFWS is implied.

## kept_tokens_dark.png, kept_tokens_light.png, kept_tokens.webp

Real output of `examples/visualize.py` with `Qwen/Qwen2.5-VL-7B-Instruct` in bf16 on the elk clip:

```bash
python examples/visualize.py --video assets/elk_trail_camera.webm --frames 32 \
    --output assets/kept_tokens_dark.png --animation assets/kept_tokens.webp
python examples/visualize.py --video assets/elk_trail_camera.webm --frames 32 \
    --output assets/kept_tokens_light.png --theme light
```
