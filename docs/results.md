# Results

[Back to the README](../README.md)

**In short.** By the paper's test (the 90 % interval of the difference lies above -1 point), PreViC
matches the unpruned model with half of the visual tokens on LLaVA-OneVision 0.5B and 7B; Qwen2.5-VL
7B needs 70 %. It has the highest
four-benchmark average of the eleven pruning methods compared at 12 of 15 settings on these models, but
[not everywhere](#where-previc-does-not-win): on Qwen3-VL 8B, ApET is ahead at every ratio
compared.

* [Where these numbers come from](#where-these-numbers-come-from)
* [PreViC against the unpruned model](#previc-against-the-unpruned-model)
* [PreViC against other pruning methods](#previc-against-other-pruning-methods)
* [Where PreViC does not win](#where-previc-does-not-win)
* [Speed and memory](#speed-and-memory)
* [What each part contributes](#what-each-part-contributes)

## Where these numbers come from

All accuracy and timing values on this page are taken from the camera-ready version of the paper (*PreViC: Predictive
Visual Compression for Video Vision-Language Models*, ICLR 2027); table numbers refer to it. The counts
of benchmark cells won and lost are ours, from its Tables 10 to 12, and so is the note that the
baselines were timed in a separate run.

**The numbers were made with the paper's research code, not with this package.** For
LLaVA-OneVision that is the original LLaVA-NeXT code base, not the `-hf` port. They have not been
re-measured with this package. On the same visual features the package keeps exactly the same tokens
as the research code (checked for Qwen2.5-VL, Qwen3-VL, Qwen3.5 and Qwen4, see
[supported_models.md](supported_models.md)), but frame sampling, preprocessing and prompt handling
can still differ. What was measured with this package is in the
[README quick start](../README.md#quick-start) and [memory.md](memory.md).

| Setting | Value |
|---|---|
| Models | LLaVA-OneVision-Qwen2 0.5B and 7B, Qwen2.5-VL 7B, Qwen3-VL-8B-Instruct |
| Benchmarks (questions) | MVBench (4,000), Video-MME (2,700), LongVideoBench (1,337), EgoSchema (500) |
| Main metric | unweighted mean of the four accuracies, in % |
| Frames | at most 32 per video |
| Decoding | `lmms-eval`, greedy, batch size 1 |
| Retain ratio `r` | requested fraction of visual tokens kept: 0.1, 0.2, 0.3, 0.5, 0.7 for every method, plus 0.4, 0.6, 0.8 for PreViC |
| PreViC configuration | the package defaults, identical for every model, benchmark and ratio |
| Noise level | one worst-case standard error of the four-benchmark average is 0.73 points |

## PreViC against the unpruned model

Four-benchmark average accuracy (%, Table 19). **Bold**: the paper's test places PreViC no more than
1.0 point below the unpruned model (the 90 % interval of the paired difference lies above -1.0).

| Model | Unpruned | r=0.1 | r=0.2 | r=0.3 | r=0.4 | r=0.5 | r=0.6 | r=0.7 | r=0.8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LLaVA-OneVision 0.5B | 41.14 | 40.80 | 40.83 | **41.10** | 40.69 | **41.00** | **40.96** | **41.49** | **40.93** |
| LLaVA-OneVision 7B | 58.86 | 57.36 | **58.71** | **59.38** | **59.33** | **59.16** | **58.65** | **59.04** | **59.14** |
| Qwen2.5-VL 7B | 61.80 | 57.13 | 59.00 | 59.62 | 60.15 | 60.69 | 61.06 | **61.46** | **61.71** |

<details>
<summary>Differences to the unpruned model with 90 % confidence intervals</summary>

| Model | r | PreViC | Unpruned | Difference (points) | 90 % CI |
|---|---:|---:|---:|---:|---|
| LLaVA-OneVision 0.5B | 0.10 | 40.80 | 41.14 | -0.341 | [-1.165, +0.462] |
| LLaVA-OneVision 0.5B | 0.20 | 40.83 | 41.14 | -0.309 | [-1.040, +0.423] |
| LLaVA-OneVision 0.5B | 0.30 | 41.10 | 41.14 | -0.044 | [-0.794, +0.687] |
| LLaVA-OneVision 0.5B | 0.40 | 40.69 | 41.14 | -0.454 | [-1.090, +0.189] |
| LLaVA-OneVision 0.5B | 0.50 | 41.00 | 41.14 | -0.140 | [-0.765, +0.465] |
| LLaVA-OneVision 0.5B | 0.60 | 40.96 | 41.14 | -0.179 | [-0.750, +0.398] |
| LLaVA-OneVision 0.5B | 0.70 | 41.49 | 41.14 | +0.346 | [-0.236, +0.909] |
| LLaVA-OneVision 0.5B | 0.80 | 40.93 | 41.14 | -0.211 | [-0.723, +0.303] |
| LLaVA-OneVision 7B | 0.10 | 57.36 | 58.86 | -1.494 | [-2.390, -0.608] |
| LLaVA-OneVision 7B | 0.20 | 58.71 | 58.86 | -0.147 | [-0.926, +0.637] |
| LLaVA-OneVision 7B | 0.30 | 59.38 | 58.86 | +0.528 | [-0.212, +1.293] |
| LLaVA-OneVision 7B | 0.40 | 59.33 | 58.86 | +0.474 | [-0.204, +1.183] |
| LLaVA-OneVision 7B | 0.50 | 59.16 | 58.86 | +0.307 | [-0.294, +0.906] |
| LLaVA-OneVision 7B | 0.60 | 58.65 | 58.86 | -0.211 | [-0.796, +0.373] |
| LLaVA-OneVision 7B | 0.70 | 59.04 | 58.86 | +0.178 | [-0.339, +0.701] |
| LLaVA-OneVision 7B | 0.80 | 59.14 | 58.86 | +0.279 | [-0.217, +0.785] |
| Qwen2.5-VL 7B | 0.10 | 57.13 | 61.80 | -4.670 | [-5.573, -3.759] |
| Qwen2.5-VL 7B | 0.20 | 59.00 | 61.80 | -2.795 | [-3.628, -1.952] |
| Qwen2.5-VL 7B | 0.30 | 59.62 | 61.80 | -2.178 | [-2.941, -1.408] |
| Qwen2.5-VL 7B | 0.40 | 60.15 | 61.80 | -1.647 | [-2.326, -0.957] |
| Qwen2.5-VL 7B | 0.50 | 60.69 | 61.80 | -1.109 | [-1.750, -0.481] |
| Qwen2.5-VL 7B | 0.60 | 61.06 | 61.80 | -0.739 | [-1.358, -0.116] |
| Qwen2.5-VL 7B | 0.70 | 61.46 | 61.80 | -0.344 | [-0.863, +0.185] |
| Qwen2.5-VL 7B | 0.80 | 61.71 | 61.80 | -0.090 | [-0.514, +0.350] |

</details>

* A value above the unpruned model means accuracy is preserved. The paper does not claim a gain, and
  neither do we.
* Qwen2.5-VL 7B pays more for pruning: 1.1 points at r=0.5, 2.2 at 0.3 and 4.7 at 0.1. At r=0.5
  most of that comes from Video-MME (-4.19); the other three benchmarks change by -0.75 to +0.80
  (Table 23).
* On LLaVA-OneVision 0.5B, r=0.4 fails the test although 0.3 passes, so read the bold cells as
  individual results and not as a smooth threshold.

## PreViC against other pruning methods

Four-benchmark average accuracy (%, Table 2) at the same requested ratio. Bold is the highest
pruned value, decided before rounding. The baselines are the ten pruning methods the paper
ran on the same evaluation; some of them also prune inside the language model or read the question,
which PreViC does not.

**LLaVA-OneVision 0.5B** (unpruned: 41.1)

| Method | r=0.1 | r=0.2 | r=0.3 | r=0.5 | r=0.7 |
|---|---:|---:|---:|---:|---:|
| PreViC | **40.8** | 40.8 | **41.1** | 41.0 | **41.5** |
| FastV | 37.2 | 38.8 | 39.6 | 39.9 | 40.3 |
| DivPrune | 39.4 | 39.8 | 40.1 | **41.1** | 41.0 |
| DyCoke | 40.1 | 40.1 | 40.7 | 40.6 | 40.8 |
| AIM | 39.0 | 40.2 | 40.4 | 40.5 | 40.5 |
| SparseVLM | 35.7 | 35.8 | 36.0 | 35.9 | 35.8 |
| PruneVid | 40.4 | **40.8** | 40.7 | 40.5 | 40.7 |
| FastVID | 38.9 | 39.8 | 40.3 | 40.7 | 40.8 |
| HoliTom | 38.4 | 39.6 | 39.7 | 40.2 | 39.9 |
| ApET | 39.5 | 40.3 | 40.3 | 40.2 | 40.7 |
| UniComp | 39.3 | 39.8 | 40.2 | 40.8 | 40.9 |

**LLaVA-OneVision 7B** (unpruned: 58.9)

| Method | r=0.1 | r=0.2 | r=0.3 | r=0.5 | r=0.7 |
|---|---:|---:|---:|---:|---:|
| PreViC | **57.4** | **58.7** | **59.4** | **59.2** | **59.0** |
| FastV | 52.7 | 55.3 | 56.4 | 57.2 | 57.2 |
| DivPrune | 55.4 | 57.5 | 57.7 | 57.5 | 58.2 |
| DyCoke | 56.4 | 56.4 | 56.3 | 57.3 | 57.9 |
| AIM | 55.2 | 58.1 | 58.2 | 57.8 | 56.9 |
| SparseVLM | 52.3 | 52.3 | 52.3 | 52.4 | 52.3 |
| PruneVid | 56.3 | 56.9 | 57.2 | 57.7 | 57.5 |
| FastVID | 56.1 | 56.9 | 57.1 | 57.8 | 57.3 |
| HoliTom | 55.1 | 57.8 | 58.3 | 57.5 | 57.5 |
| ApET | 55.5 | 58.2 | 57.7 | 57.1 | 57.2 |
| UniComp | 56.6 | 58.1 | 58.5 | 58.1 | 58.1 |

**Qwen2.5-VL 7B** (unpruned: 61.8)

| Method | r=0.1 | r=0.2 | r=0.3 | r=0.5 | r=0.7 |
|---|---:|---:|---:|---:|---:|
| PreViC | 57.1 | **59.0** | **59.6** | **60.7** | **61.5** |
| FastV | 53.8 | 56.4 | 57.5 | 58.3 | 58.8 |
| DivPrune | 55.3 | 57.8 | 57.9 | 58.2 | 58.2 |
| DyCoke | 55.2 | 55.2 | 55.2 | 58.3 | 58.8 |
| AIM | 55.6 | 57.4 | 58.0 | 58.6 | 59.0 |
| SparseVLM | 52.6 | 52.5 | 52.8 | 52.7 | 52.6 |
| PruneVid | **58.0** | 58.4 | 58.2 | 58.4 | 58.4 |
| FastVID | 55.3 | 56.8 | 57.9 | 58.4 | 58.1 |
| HoliTom | 54.7 | 55.9 | 57.4 | 57.8 | 58.4 |
| ApET | 55.7 | 57.4 | 57.9 | 59.0 | 58.6 |
| UniComp | 54.5 | 54.6 | 54.6 | 54.8 | 55.1 |

* PreViC has the highest average at 12 of the 15 settings. Against the strongest baseline of each
  setting, the 90 % interval of the difference is above zero at six of those 12 (r=0.3, 0.5 and 0.7
  on both 7B models) and contains zero at the other six.
* Averaged over all 15 settings the lead runs from 1.12 points (PruneVid) to 6.18 points
  (SparseVLM) (Table 8).
* The comparison is by *requested* ratio. The scores of SparseVLM at all ratios, and of DyCoke
  between 0.1 and 0.2, hardly change, so read those rows as nearly fixed operating points.

## Where PreViC does not win

**Three of the 15 averages above.** PruneVid leads on LLaVA-OneVision 0.5B at r=0.2 (by 0.02
points) and on Qwen2.5-VL 7B at r=0.1 (by 0.85), DivPrune on LLaVA-OneVision 0.5B at r=0.5 (by 0.15).
All three 90 % intervals contain zero.

**Qwen3-VL 8B.** ApET has the highest average at every ratio compared, 0.53, 0.63 and 0.41 points
above PreViC, and FastVID is 0.10 above it at r=0.1. The paper compares only these three
baselines on this model (Table 15):

| r | Method | MVBench | Video-MME | EgoSchema | LongVideoBench | Average |
|---:|---|---:|---:|---:|---:|---:|
| 1.0 | unpruned | 69.25 | 65.33 | 68.80 | 59.99 | 65.84 |
| 0.1 | PreViC | 65.83 | 56.19 | 60.60 | 58.49 | 60.27 |
| 0.1 | DivPrune | 61.50 | 58.59 | 57.60 | 54.97 | 58.17 |
| 0.1 | FastVID | 63.45 | 58.41 | 62.20 | 57.44 | 60.37 |
| 0.1 | ApET | 64.83 | 58.56 | 61.20 | 58.64 | 60.80 |
| 0.2 | PreViC | 68.35 | 61.04 | 64.00 | 59.76 | 63.29 |
| 0.3 | PreViC | 68.30 | 62.04 | 65.00 | 58.86 | 63.55 |
| 0.3 | DivPrune | 66.35 | 62.93 | 65.20 | 57.74 | 63.05 |
| 0.3 | FastVID | 67.53 | 62.89 | 64.00 | 58.64 | 63.26 |
| 0.3 | ApET | 68.33 | 62.22 | 67.00 | 59.16 | 64.18 |
| 0.5 | PreViC | 68.55 | 64.04 | 68.00 | 59.61 | 65.05 |
| 0.5 | DivPrune | 67.48 | 64.41 | 65.60 | 59.09 | 64.14 |
| 0.5 | FastVID | 67.25 | 63.89 | 64.00 | 59.31 | 63.61 |
| 0.5 | ApET | 69.23 | 64.07 | 68.40 | 60.13 | 65.46 |
| 0.7 | PreViC | 68.70 | 65.15 | 69.40 | 60.21 | 65.86 |

**Single benchmarks.** The average hides a spread. Below, PreViC with the best of the ten baselines
for that cell in parentheses (from Tables 10-12; bold where PreViC is higher). PreViC is ahead of
all ten in 30 of these 60 cells. It is strongest on MVBench (12 of 15 cells), behind the best
baseline on EgoSchema in 14 of 15, and clearly behind PruneVid on Video-MME with Qwen2.5-VL 7B up to r=0.5. The best
baseline is a different method from cell to cell, which favors the number in parentheses.

| Model | Benchmark | Unpruned | r=0.1 | r=0.2 | r=0.3 | r=0.5 | r=0.7 |
|---|---|---:|---:|---:|---:|---:|---:|
| LLaVA-OneVision 0.5B | MVBench | 46.78 | 45.50 (45.88 DyCoke) | **46.05** (45.93 PruneVid) | **46.55** (46.13 DivPrune/DyCoke) | 46.78 (46.88 DivPrune) | 46.93 (47.18 DyCoke) |
| LLaVA-OneVision 0.5B | Video-MME | 43.81 | **44.07** (43.59 PruneVid) | 43.93 (44.67 PruneVid) | **44.04** (43.93 UniComp) | **44.78** (44.44 DyCoke) | **44.85** (44.41 DyCoke) |
| LLaVA-OneVision 0.5B | EgoSchema | 26.40 | 26.80 (27.20 HoliTom) | 26.60 (27.20 UniComp) | 27.20 (28.20 UniComp) | 25.40 (28.80 UniComp) | 26.00 (28.00 UniComp) |
| LLaVA-OneVision 0.5B | LongVideoBench | 47.57 | **46.82** (46.60 PruneVid) | 46.75 (47.20 PruneVid) | 46.60 (47.05 DyCoke) | 47.05 (47.20 DyCoke) | **48.17** (47.42 DivPrune) |
| LLaVA-OneVision 7B | MVBench | 58.28 | **57.80** (57.50 DyCoke) | **58.20** (57.50 DyCoke) | **58.15** (57.10 AIM) | **58.38** (55.83 HoliTom) | **58.35** (56.78 DivPrune) |
| LLaVA-OneVision 7B | Video-MME | 58.41 | 54.78 (56.81 PruneVid) | 57.37 (57.85 UniComp) | **58.22** (58.07 HoliTom/UniComp) | **59.26** (58.04 PruneVid) | **59.30** (58.22 UniComp) |
| LLaVA-OneVision 7B | EgoSchema | 62.20 | 61.60 (62.80 UniComp) | 62.80 (65.80 HoliTom) | 63.20 (63.80 UniComp) | 62.40 (63.60 UniComp) | 61.80 (64.20 UniComp) |
| LLaVA-OneVision 7B | LongVideoBench | 56.54 | **55.27** (55.20 ApET) | 56.47 (58.04 ApET) | **57.97** (57.52 DivPrune) | 56.62 (57.37 AIM) | 56.69 (56.69 FastV) |
| Qwen2.5-VL 7B | MVBench | 68.50 | **64.40** (63.23 PruneVid) | **66.15** (63.45 PruneVid) | **66.90** (63.28 DivPrune) | **67.75** (63.60 AIM) | **68.28** (63.65 ApET) |
| Qwen2.5-VL 7B | Video-MME | 61.41 | 52.30 (57.74 PruneVid) | 54.07 (58.04 PruneVid) | 55.52 (58.41 PruneVid) | 57.22 (58.74 PruneVid) | **59.48** (59.07 FastV) |
| Qwen2.5-VL 7B | EgoSchema | 58.80 | 55.80 (57.00 UniComp) | 58.20 (58.80 DivPrune) | 58.40 (59.40 FastVID/FastV) | 59.60 (60.00 ApET) | **59.80** (59.00 HoliTom) |
| Qwen2.5-VL 7B | LongVideoBench | 58.49 | **56.02** (54.15 PruneVid) | **57.59** (55.20 ApET) | **57.67** (55.27 ApET) | **58.19** (55.35 ApET) | **58.26** (55.95 ApET) |

**Counting and fine-grained motion.** PreViC drops what it can predict, and repeated evidence is
predictable. In the MVBench tasks at r=0.7, `moving count` and `fine-grained action` are the only
two that lose accuracy on all three models. Difference to the unpruned model in points (Table 13; 200
questions per task, so single entries are noisy):

<details>
<summary>All 20 MVBench tasks</summary>

| Task | LLaVA-OneVision 0.5B | LLaVA-OneVision 7B | Qwen2.5-VL 7B |
|---|---:|---:|---:|
| action antonym | +0.50 | -3.00 | +0.50 |
| action count | -0.50 | +1.00 | +0.00 |
| action localization | +0.50 | -1.00 | -2.50 |
| action prediction | +2.00 | +5.50 | +1.50 |
| action sequence | +0.50 | +2.00 | +1.00 |
| character order | -2.00 | +2.50 | -0.50 |
| counterfactual inference | +3.50 | +1.50 | +0.50 |
| egocentric navigation | +0.50 | +1.00 | -2.50 |
| episodic reasoning | +0.00 | -3.50 | +1.00 |
| fine-grained action | -1.00 | -1.00 | -1.50 |
| fine-grained pose | -1.00 | -1.50 | +0.50 |
| moving attribute | -2.00 | +0.50 | +0.50 |
| moving count | -4.00 | -2.50 | -2.50 |
| moving direction | +1.00 | +1.00 | +0.00 |
| object existence | +3.50 | -1.50 | +0.00 |
| object interaction | +2.00 | +0.50 | +0.00 |
| object shuffle | +0.50 | -1.50 | +1.50 |
| scene transition | -1.50 | +0.00 | -1.00 |
| state change | +2.00 | +0.50 | +1.50 |
| unexpected action | -1.50 | +1.00 | -2.50 |

</details>

**It does not see the question.** One pruned video can serve many questions, but tokens that matter
only for one particular question can be dropped.

**Not tested in the paper:** more than 32 frames per video.

## Speed and memory

LLaVA-OneVision 7B, one request, NVIDIA RTX 6000 Ada (Table 5). This time to first token (TTFT)
**includes video decoding and preprocessing**, which PreViC does not touch; the TTFT in the README
starts at `generate` and does not include them.

| Stage | Unpruned | r=0.5 | r=0.3 |
|---|---:|---:|---:|
| Video decode + preprocessing (ms) | 2,427.3 | 2,425.0 | 2,403.2 |
| Vision encoder (ms) | 415.95 | 417.13 | 416.48 |
| Projector (ms) | 5.57 | 5.70 | 5.65 |
| PreViC (ms) | - | 15.12 | 14.43 |
| LLM prefill (ms) | 973.93 | 448.00 (-54.0 %) | 290.97 (-70.1 %) |
| **TTFT (ms)** | **3,822.7** | **3,311.0** | **3,130.8** (-18.1 %) |
| Memory allocated by prefill (GiB) | 5.78 | 2.96 (-48.9 %) | 1.80 (-68.8 %) |

Prefill is 25.5 % of TTFT here, which bounds what any pruning before the language model can save in
TTFT. The memory of the prefill follows the token count much more closely.

The paper also lists the TTFT of the ten baselines at r=0.3 (3.145 to 4.590 s against 3.131 s for
PreViC, Table 4). We do not read a speed ranking into it: the baselines were timed in a separate
run.

**Several questions about one video.** PreViC does not look at the question, so the KV cache of the
pruned video can be built once and reused. LLM time to the first token, summed over the questions
(LLaVA-OneVision 7B, r=0.5, same GPU model, Table 24):

| Questions | Rebuild each time (s) | Reuse the cache (s) | Ratio |
|---:|---:|---:|---:|
| 1 | 0.399 | 0.399 | 1.0x |
| 4 | 1.673 | 0.602 | 2.8x |
| 16 | 6.848 | 0.998 | 6.9x |
| 64 | 28.236 | 2.580 | 10.9x |

Both columns use PreViC. This counts language-model time only, without video decoding, vision
encoding or selection, so it is not an end-to-end speedup. The package does not ship a helper for
this reuse.

## What each part contributes

MVBench accuracy (%) on LLaVA-OneVision 7B (Table 6). Ranking tokens by how badly the anchor frames
predict them matters most; choosing the anchors by novelty instead of at random matters less, and
no longer at r=0.3.

| Variant | r=0.1 | r=0.2 | r=0.3 |
|---|---:|---:|---:|
| PreViC | 57.800 | 58.200 | 58.150 |
| random reference tokens instead of anchor frames | 56.850 | 57.750 | 58.100 |
| random ranking instead of the prediction residual | 55.575 | 56.725 | 57.250 |

Splitting the non-anchor budget equally over the frames, instead of ranking over the whole video,
works about as well: it is higher in 11 of 20 comparisons, PreViC in 8, with gaps of at most 0.75
points (Table 18). The sensitivity to each option is in [options.md](options.md).
