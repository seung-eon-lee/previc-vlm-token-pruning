# Memory

[Back to the README](../README.md)

Where the GPU memory of one `generate` call goes, what PreViC shrinks, and what it does not. All
numbers were measured with this package on the bundled clip and one RTX A5000 (24 GB, bf16).
Memory is the most PyTorch allocated on the GPU (GB = 10^9 bytes).

* **Shrinks with the kept tokens:** the KV cache, prefill and decode.
* **Does not shrink:** the model weights and the vision encoder, which still sees every frame. This
  is why the peak of the whole call falls much less than the KV cache.
* **Moves the saving into the peak:** encoding the video in chunks, at a small cost in time and
  with slightly different bf16 rounding ([below](#encode-the-video-in-chunks)).

## Memory by stage

`examples/memory_profile.py` hooks every attention, MLP and norm module and charges each stretch of
one `generate` call to its stage. Peak memory per stage in GB above the weights and inputs, with
the change against the unpruned call (16 frames, RTX A5000, bf16, 48 new tokens):

| Model | Stage | unpruned | r=0.5 | r=0.3 | r=0.1 |
|---|---|---:|---:|---:|---:|
| Qwen2.5-VL-7B | vision encoder | 0.448 | 0.448 (-0.000, -0%) | 0.448 (-0.000, -0%) | 0.448 (-0.000, -0%) |
|  | PreViC selection + merge | 0.172 | 0.157 (-0.015, -9%) | 0.157 (-0.015, -9%) | 0.157 (-0.015, -9%) |
|  | LLM prefill | 0.549 | 0.289 (-0.260, -47%) | 0.185 (-0.365, -66%) | 0.082 (-0.467, -85%) |
|  | decode | 0.189 | 0.111 (-0.077, -41%) | 0.079 (-0.110, -58%) | 0.048 (-0.141, -75%) |
|  | **whole call (peak)** | 0.549 | 0.448 (-0.102, -19%) | 0.448 (-0.102, -19%) | 0.448 (-0.102, -19%) |
| | KV cache (end of call) | 0.141 | 0.073 (-0.069, -48%) | 0.045 (-0.096, -68%) | 0.018 (-0.123, -87%) |
| Qwen3-VL-8B | vision encoder | 0.378 | 0.378 (-0.000, -0%) | 0.378 (-0.000, -0%) | 0.378 (-0.000, -0%) |
|  | PreViC selection + merge | 0.187 | 0.178 (-0.009, -5%) | 0.178 (-0.009, -5%) | 0.178 (-0.009, -5%) |
|  | LLM prefill | 0.606 | 0.323 (-0.283, -47%) | 0.211 (-0.395, -65%) | 0.095 (-0.511, -84%) |
|  | decode | 0.359 | 0.200 (-0.160, -44%) | 0.133 (-0.226, -63%) | 0.069 (-0.290, -81%) |
|  | **whole call (peak)** | 0.606 | 0.378 (-0.229, -38%) | 0.378 (-0.228, -38%) | 0.378 (-0.229, -38%) |
| | KV cache (end of call) | 0.279 | 0.149 (-0.130, -47%) | 0.097 (-0.182, -65%) | 0.045 (-0.234, -84%) |

* **Prefill and decode shrink with the kept tokens.** Prefill memory is the KV cache built so far
  plus each layer's MLP activations for the whole prompt, so it drops by 47 / 66 / 85 %
  (Qwen2.5-VL); decode is mostly the KV cache, which drops by 48 / 68 / 87 %. The stage peaks fall a
  little less than the token count because about 0.02-0.03 GB in each does not depend on it.
* **The vision encoder does not.** PreViC selects from the encoder's output, so the encoder still
  sees every frame (Qwen2.5-VL: 9,568 patches before the 2x2 merge). Once prefill is smaller, the
  encoder sets the peak of the whole call, which is why the call peak falls by only 19 % / 38 %.
* **PreViC's own selection step** stays below the unpruned merge step: it scores tokens in
  blocks, so its temporary memory is bounded (the kept tokens are identical to scoring all at
  once, checked against the research implementation on real checkpoints).

## Encode the video in chunks

The vision encoders of Qwen2-VL, Qwen2.5-VL and Qwen3-VL attend only within one temporal unit (two
frames), so the video can be encoded one unit at a time: `previc.hf.chunk_vision(model, units=1)`
(or `--vision-chunk 1` in the two example scripts). This is independent of PreViC and applies to
the unpruned baseline too. The encoder's peak falls to about a quarter (Qwen2.5-VL, 16 frames:
0.448 to 0.115 GB; it still grows with the frames because the features of every frame are kept),
and the peak of the call follows the language model, which PreViC shrinks. Peak of the whole call
(GB above weights and inputs, change against unpruned with the same encoding):

| Model | Frames | Vision encoding | unpruned | r=0.5 | r=0.3 | r=0.1 |
|---|---:|---|---:|---:|---:|---:|
| Qwen2.5-VL-7B | 16 | all at once | 0.549 | 0.448 (-0.102, -19%) | 0.448 (-0.102, -19%) | 0.448 (-0.102, -19%) |
| Qwen2.5-VL-7B | 16 | 1 unit per call | 0.545 | 0.291 (-0.254, -47%) | 0.184 (-0.361, -66%) | 0.157 (-0.389, -71%) |
| Qwen2.5-VL-7B | 32 | all at once | 1.083 | 0.894 (-0.189, -17%) | 0.894 (-0.189, -17%) | 0.894 (-0.189, -17%) |
| Qwen2.5-VL-7B | 32 | 1 unit per call | 1.082 | 0.570 (-0.512, -47%) | 0.364 (-0.719, -66%) | 0.267 (-0.815, -75%) |
| Qwen2.5-VL-7B | 64 | all at once | 2.160 | 1.781 (-0.378, -18%) | 1.781 (-0.378, -18%) | 1.781 (-0.378, -18%) |
| Qwen2.5-VL-7B | 64 | 1 unit per call | 2.159 | 1.132 (-1.027, -48%) | 0.723 (-1.436, -66%) | 0.489 (-1.670, -77%) |
| Qwen3-VL-8B | 16 | all at once | 0.606 | 0.378 (-0.229, -38%) | 0.378 (-0.228, -38%) | 0.378 (-0.229, -38%) |
| Qwen3-VL-8B | 16 | 1 unit per call | 0.610 | 0.325 (-0.285, -47%) | 0.214 (-0.396, -65%) | 0.179 (-0.431, -71%) |
| Qwen3-VL-8B | 64 | all at once | 2.393 | 1.511 (-0.882, -37%) | 1.511 (-0.882, -37%) | 1.511 (-0.882, -37%) |
| Qwen3-VL-8B | 64 | 1 unit per call | 2.400 | 1.270 (-1.130, -47%) | 0.815 (-1.585, -66%) | 0.716 (-1.684, -70%) |

More frames alone do not help: the encoder and the prefill both grow linearly with the frames, so
without chunking the saving stays at about 18 % (Qwen2.5-VL) and the stage that sets the peak does
not change. With chunking it follows the kept
tokens down to r=0.3 at every length (-47 % / -66 %), and the absolute saving grows with the video
(64 frames, r=0.3: 1.44 GB); at r=0.1 the chunked encoder and the selection step become the floor.
With the weights included (16.6 GB for Qwen2.5-VL-7B in bf16) the share of total GPU memory is
smaller: at r=0.3 the peak goes from 17.19 to 16.82 GB (-2.1 %) at 16 frames and from 18.93 to
17.49 GB (-7.6 %) at 64 frames. It should be larger with quantized weights, which we have not
measured yet.

### Costs of chunked encoding

Measured on the same clip (16 frames, RTX A5000):

* **Time.** Eight encoder calls instead of one add about 0.12 s to TTFT on Qwen2.5-VL-7B
  (0.83 to 0.96 s unpruned) and 0.05 s on Qwen3-VL-8B. PreViC's TTFT saving stays
  (r=0.3: -30 % / -40 % against the chunked unpruned run).
* **bf16 rounding.** In fp32 the chunked features match the all-at-once encoder to 1e-5. In bf16
  they drift apart layer by layer (patch embedding identical, mean token cosine 0.99999 after
  the first block, 0.9966 at the output for Qwen2.5-VL), because different call shapes round
  differently. Measured against the fp32 encoder, both bf16 variants are equally far off (mean
  relative error 7.6 % for both on Qwen2.5-VL, 5.7 % / 5.8 % on Qwen3-VL), and PreViC's kept set
  overlaps the fp32 kept set about as much (Jaccard 0.89-0.94 chunked vs 0.92-0.93 all at once at
  r=0.5 / 0.3, Qwen2.5-VL). Generated text is not bit-identical: in our 20 profiling runs
  (2 models, 16-64 frames, 4 settings) 10 answers changed, some in content. We have not measured
  benchmark accuracy with chunked encoding.
