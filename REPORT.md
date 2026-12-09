# Semantic Foveated Diffusion: session 1 report (2026-11-22)

What we tested, how, and what came out, including the ideas that did not work. All numbers come from
`outputs/experiments/2026-11-22_*` (CSV + images per experiment) via
[scripts/make_report_assets.py](scripts/make_report_assets.py), which also writes every figure below and
`docs/report/report_data.json`. The running log with every decision is [EXPERIMENTS.md](EXPERIMENTS.md).

## Contents

1. [Summary](#1-summary)
2. [The method in one picture](#2-the-method-in-one-picture)
3. [How we tested](#3-how-we-tested)
4. [Finding 1: the re-noise level was wrong](#4-finding-1-the-re-noise-level-was-wrong)
5. [Experiment: speed vs quality (honest baselines)](#5-experiment-speed-vs-quality-honest-baselines)
6. [Experiment: several focus objects per scene](#6-experiment-several-focus-objects-per-scene)
7. [Experiment: the model's own attention as the localizer](#7-experiment-the-models-own-attention-as-the-localizer)
8. [Experiment: 2K detail at 1K cost (negative)](#8-experiment-2k-detail-at-1k-cost-negative)
9. [Experiment: single pass "look, then focus" (negative)](#9-experiment-single-pass-look-then-focus-negative)
10. [Earlier: shorter text padding (dropped)](#10-earlier-shorter-text-padding-dropped)
11. [All ablations in one table](#11-all-ablations-in-one-table)
12. [Engineering notes](#12-engineering-notes)
13. [Limitations](#13-limitations)
14. [Next steps](#14-next-steps)
15. [Reproduce](#15-reproduce)

---

## 1. Summary

| | Result | Verdict |
|---|---|---|
| **Re-noise level (t_switch)** | The teammate's 0.85 for small objects keeps the draft's layout but adds almost no detail (focus TOPIQ 0.39 vs Full HR 0.71). **0.95 gives Full-HR-level detail at the same cost** (0.69), but the image drifts further from the draft, and on a few scenes the object changes (section 4). | Trade-off; 0.95 is the new default |
| **Speed vs quality** | Below ~3 s per image **ours beats Full HR**: same focus detail and a clearly higher PickScore at lower latency (e.g. 2.27 s vs Full HR 7 steps at 2.87 s: PickScore +0.50 [0.30, 0.70]). Above ~4 s, Full HR's detail ceiling is higher (0.71–0.73 vs 0.69). | Works, honest headline |
| **Several focus objects** | Today's single-focus foveation leaves 69% of far objects without high-res tokens. Covering every object reaches Full-HR detail on far objects (0.60–0.645 vs 0.635), **no retraining needed**. | Works (the new contribution) |
| **Model's own attention as localizer** | On the same draft, points at the right object far more often than CLIPSeg (87% vs 70% of objects, 10 wins to 1). Same far-object detail as CLIPSeg masks with fewer missed objects (far 5% vs 7% on the t 0.85 run, 7% vs 14% at t 0.95), but the probe currently costs +0.44 s. | Works; needs a cheaper probe |
| **2K detail at 1K cost** | Ours at 2K ≈ a bicubic-upscaled 1K image; 1K + Real-ESRGAN is better and faster. | Did not work |
| **Single pass "look, then focus"** | Same quality as the two-stage method with a 5-step draft, but slower. | Did not work; dropped |
| **Shorter text padding** (earlier) | 1.1–1.25× faster but changes the image (objects shrink). | Dropped |

**New default configuration:** two-stage, 256² draft with 14 steps, t_switch **0.95**, 7 refine steps, per-object
mask, `fov_random` LoRA. 2.27 s per 1024² image on an RTX 5090 (Full HR: 2.9 s at 7 steps, 4.1 s at 10,
11.2 s at 28).

## 2. The method in one picture

```
prompt ─► Stage 1: draft at 256²  (14 steps, base LoRA)
              │
              ├─► find the focus object(s) in the draft  (CLIPSeg, or the generator's own attention)
              │        └─► block mask: full-res tokens inside, half-res tokens outside
              ▼
          Stage 2: upsample + VAE-encode the draft, add noise back to t_switch,
                   denoise on a mixed grid (focus 1024², periphery 512²) with the foveated LoRA
              │
              ▼
          decode both grids, blend with a soft mask  ─►  1024² image
```

The saving comes from Stage 2: a typical small-object mask keeps ~1,400 tokens instead of 4,096.
Classifier-free guidance (scale 4, negative prompt "blurry, out of focus…") runs two model passes per step.

## 3. How we tested

**Hardware and model.** One RTX 5090 (32 GB) on Vast.ai, FLUX.2-klein-base-4B through DiffSynth-Studio, the
`bchao1/foveated-diffusion` LoRAs. All latencies include every stage (draft, mask, refine, decode); speed-vs-quality
latencies are the median of 3 warm runs.

**Benchmarks.**

| set | prompts | used for |
|---|---|---|
| small-object | 60 | speed vs quality, single pass |
| large-subject | 12 | speed vs quality |
| multi-object (new) | 24 scenes, 54 objects: 12 near+far, 6 two-far, 6 three-object | multi-object, single pass, 2K |

**Metrics (fixed before running).**
- *Focus detail*: TOPIQ-NR and MUSIQ (pyiqa) on a square crop around each object. Higher is better.
- *Overall preference*: PickScore (a model trained on human preferences). It sees a 224 px thumbnail, so it
  measures overall look and prompt fit, not fine detail.
- *Where the objects are*: **OWLv2**, a detector from a different model family than CLIPSeg. CLIPSeg chooses our
  mask, so using it to grade us would be circular.
- *Coverage*: fraction of an object's OWLv2 box (found on the all-full-res output, which has the same layout) that
  lies inside the high-res mask.
- Every table gives the mean and a 95% bootstrap confidence interval; method-vs-method comparisons are paired on the
  same prompts.

**Decision rules** were written into [EXPERIMENTS.md](EXPERIMENTS.md) before each run, so a result could not be
reinterpreted afterwards. Two of the four new ideas failed their rule and were dropped.

**Fairness changes vs the earlier evaluation.** Full HR at 5, 7, 10, 14, 20 and 28 steps (not only 28); a
"generate at 512² and upscale" baseline; an "all tokens full-res" version of our own pipeline; an equal-token-budget
control for the multi-object masks.

## 4. Finding 1: the re-noise level is a detail-vs-faithfulness trade-off

**What t_switch is.** The model works on a noise scale from t = 1 (pure noise) to t = 0 (finished image). Stage 2
does not start from pure noise. It upsamples and VAE-encodes the draft, adds noise back up to `t_switch`, and
denoises from there:

```
z = (1 − t_switch) · draft + t_switch · noise
```

`set_flux2_subtrajectory_timesteps` (teammate's code) makes the first noise level exactly `t_switch`.
- **Low t_switch:** much of the draft survives. The output stays close to the draft, including its blur.
- **High t_switch:** only the coarse layout and colours survive. The model can redraw fine detail, but it is also free
  to change objects and the layout.
- **Cost:** the step count is fixed (7–14 steps), so every t_switch costs the same. The steps only cover a longer
  stretch of the noise scale.

**Where 0.85 came from.** The teammate's commit `3d10ad1` (2026-11-09) set it on purpose:
- `scripts/run_benchmark.py`: `--t_switch` default 0.85. The function itself defaults to 0.50; the scripts pass 0.85.
- `README.md`: "Re-noise to t = 0.85".
- `RESULTS.md`: *small objects use 0.85*, because "at 0.9 and above, the object's content drifts (e.g. the pocket
  watch turned into a different object)"; *large subjects use 0.95*, because at 0.85 Stage 2 added no detail to them.
  Their ablation compared 0.85 and 0.95 on 4 prompts.

So 0.85 was a deliberate choice for faithfulness, not a bug. What we found is how much detail it costs.

**Detail.** At 0.85 the draft's blur is never repaired: the "high-res" region looks like the draft.

| small-object prompts (60) | focus TOPIQ | focus MUSIQ | latency |
|---|---|---|---|
| ours, t_switch 0.85 (old default) | 0.389 | 41.8 | 3.47 s |
| **ours, t_switch 0.95** | **0.687** | **61.3** | 3.47 s |
| Full HR 14 steps | 0.724 | 61.8 | 5.65 s |

Same cost, almost double the detail. On the multi-object scenes the old setting was no better than the blurry
draft itself (far objects: draft 0.26, ours at 0.85 0.28, ours at 0.95 0.61 TOPIQ). This also explains the teammate's earlier numbers (small objects at 0.85 had
8× less high-frequency energy than Full HR; large subjects at 0.95 matched it).

| | Full HR 10 steps | ours, t 0.85 | ours, t 0.95 |
|---|---|---|---|
| violinist (id 32) | ![](docs/report/assets/i2_032_fullhr10.jpg) | ![](docs/report/assets/i2_032_t085.jpg) | ![](docs/report/assets/i2_032_t095.jpg) |
| lifeguard tower (id 58) | ![](docs/report/assets/i2_058_fullhr10.jpg) | ![](docs/report/assets/i2_058_t085.jpg) | ![](docs/report/assets/i2_058_t095.jpg) |

**Faithfulness: the drift is real.** None of our headline metrics (TOPIQ, MUSIQ, PickScore) measure how close the
output stays to the draft. The teammate's own pocket-watch prompt (id 15) shows the cost of 0.95:

| | Full HR 14 steps | ours, t 0.85 | ours, t 0.95 |
|---|---|---|---|
| pocket watch (id 15) | ![](docs/report/assets/i2_015_fullhr14.jpg) | ![](docs/report/assets/i2_015_t085.jpg) | ![](docs/report/assets/i2_015_t095.jpg) |

- **t 0.85:** the scene is the draft's. The watch in the corner is clearly a watch with a face, but soft.
- **t 0.95:** sharper, but the desk is rearranged: books become a leather case, a ring appears by the mug. The corner
  "watch" turns into a closed gold locket, and a second pocket watch appears on the paper in the middle.

Over all 60 small-object prompts (`2026-11-22_idea2_pareto`, 14 refine steps):

| | t 0.85 | t 0.95 | Full HR 14 |
|---|---|---|---|
| focus detail (TOPIQ) | 0.389 | **0.687** | 0.724 |
| object detected (OWLv2 score on the focus box) | **0.646** | 0.623 | 0.560 |
| object matches its text (focus CLIP) | 30.1 | **30.8** | 30.4 |
| overall preference (PickScore) | 22.22 | **22.52** | 22.48 |

- **On average 0.95 still draws the right object.** Its detection score is above Full HR's, and no scene falls below 0.2
  at either setting.
- **Some scenes drift.** From 0.85 to 0.95 the detection score falls by 0.2–0.3 on five scenes (ids 15, 17, 27, 39, 49);
  the pocket watch is one of them.
- **The draft stops fixing the layout.** At 0.95 it is a loose guide (this also lowers the coverage numbers in
  section 6).

Not measured yet: the distance between draft and output (LPIPS draft → final, inside and outside the mask) at both
settings. The multi-object runs saved their drafts (`lr_draft.jpg` per scene, both t 0.85 and t 0.95 runs), so this
needs no GPU for those 24 scenes; the speed-vs-quality run did not save drafts. A possible fix to test:
redraw only the focus region from 0.95 and keep the background tied to the draft (re-inject the noised draft outside
the mask during the first refine steps), to get the detail without the layout drift.

## 5. Experiment: speed vs quality (honest baselines)

**Question.** Is ours better than Full HR at every speed, not only against 28-step Full HR? Which step split is best?
How much of the gain is foveation rather than the two-stage design?

**Why this question.** The earlier headline ("3.2× faster than Full HR") compared ours against Full HR at 28 steps.
But Full HR barely improves after ~10 steps, so anyone in a hurry would just run Full HR with fewer steps. The fair
question is: **at a fixed time budget per image, which method gives the better image?**

**How to read the numbers.**
- **Latency (seconds)** = time to generate one 1024×1024 image on the RTX 5090: draft, mask, refinement and decode.
  Text encoding is cached and excluded for every method (it is the same for all). Median of 3 repeats on 8 prompts.
  Nothing here is about video.
- **Focus TOPIQ (0–1)** = sharpness and detail of the object, judged on a crop around it. Higher is better.
- **PickScore (~21–23)** = a model trained on human choices that judges the whole image at 224 px: composition,
  coherence, prompt match, not fine detail. A lead of +0.5 means roughly 62% of people would prefer that image,
  +1.0 roughly 73%.
- **The chart:** x = seconds, y = focus detail, so **up-left is better**. The Full HR points form a line ("the best
  Full HR can do in X seconds"); a point of ours above or left of that line beats Full HR at that budget.

**The result in one table:**

| time budget | Full HR | ours | winner |
|---|---|---|---|
| ~2 s | 5 steps: 2.08 s, detail 0.645 | 1.71 s, detail 0.665 | **ours**: faster, same detail, PickScore +1.05 |
| ~2.5–3 s | 7 steps: 2.87 s, detail 0.684 | 2.27 s, detail 0.684 | **ours**: faster, same detail, PickScore +0.50 |
| ~4 s | 10 steps: 4.07 s, detail 0.713 | best possible: 0.687 (3.47 s) | **Full HR**, slightly more detail |
| 5–11 s | 14–28 steps: detail 0.72–0.73 | cannot go higher | **Full HR** |

- **Why ours wins when time is short:** Full HR with 5–7 steps does not have enough steps to get the whole image right,
  so it degrades everywhere (low PickScore). Ours gets the layout cheaply from 14 steps on a tiny 256² draft and spends
  the expensive full-resolution steps only on the object.
- **Why ours stops improving:** at 14 refine steps our detail is 0.687 and more steps do not help; Full HR keeps rising
  to 0.72–0.73. With 4+ s per image, plain Full HR is the better choice.

**In one sentence:** when an image is needed in under ~3 s, ours gives the same object detail as Full HR and a
better-looking image overall, faster; with a bigger budget, plain Full HR is better.

**What we ran.** 72 prompts × 16 methods: Full HR at 5/7/10/14/20/28 steps; 512² generation upscaled; ours with draft
{5, 14} × refine {7, 10, 14} steps at t_switch 0.95; ours at the old 0.85; ours with every token full-res.
Scripts: [run_pareto.py](scripts/run_pareto.py), curves [make_curves.py](scripts/make_curves.py).

![speed vs quality](docs/report/assets/i2_curve.png)

| small-object prompts (60) | latency s | focus TOPIQ | focus MUSIQ | PickScore |
|---|---|---|---|---|
| Full HR 5 steps | 2.08 | 0.645 | 49.4 | 21.07 |
| Full HR 7 steps | 2.87 | 0.684 | 55.5 | 21.83 |
| Full HR 10 steps | 4.07 | 0.713 | 60.0 | 22.30 |
| Full HR 14 steps | 5.65 | 0.724 | 61.8 | 22.48 |
| Full HR 28 steps | 11.19 | 0.725 | 63.3 | 22.65 |
| 512² generation, upscaled | 3.23 | 0.439 | 45.6 | 22.73 |
| ours, draft 5 + refine 7 | **1.71** | 0.665 | 56.5 | 22.12 |
| **ours, draft 14 + refine 7** | **2.27** | **0.684** | 61.1 | **22.33** |
| ours, draft 14 + refine 10 | 2.78 | 0.685 | 61.3 | 22.44 |
| ours, draft 14 + refine 14 | 3.47 | 0.687 | 61.3 | 22.52 |
| ours, all tokens full-res | 6.58 | 0.471 | 48.9 | 22.34 |

Paired differences (same 60 prompts, mean [95% CI]):

| comparison | Δ focus TOPIQ | Δ PickScore |
|---|---|---|
| ours d14+r7 (2.27 s) − Full HR 7 (2.87 s) | −0.001 [−0.027, +0.023] | **+0.50 [+0.30, +0.70]** |
| ours d5+r7 (1.71 s) − Full HR 5 (2.08 s) | +0.020 [−0.014, +0.056] | **+1.05 [+0.80, +1.31]** |
| ours d14+r10 (2.78 s) − Full HR 10 (4.07 s) | −0.028 [−0.052, −0.004] | +0.14 [−0.04, +0.30] |

**What it shows.**
1. **Below ~3 s, ours wins**: equal focus detail and clearly preferred images, at lower latency. Full HR with
   5–7 steps degrades the whole image; ours gets its layout from a cheap 14-step draft.
2. **Above ~4 s, Full HR has the higher ceiling** (0.71–0.73 vs 0.69). Full HR barely improves past 10 steps.
3. **Foveation is doing real work**: inside our own pipeline, the foveated version beats "all tokens full-res"
   on detail (0.685 vs 0.471) and is 2.4× faster. (Why all-full-res is so much worse is not yet understood; see
   Limitations.)
4. 512² + upscale gets the highest PickScore with the worst detail, which confirms PickScore cannot see fine detail.
5. **Large subjects** (12 prompts): masks cover ~55% of the image, so ours is slower (3.9 s) and Full HR 7 is better
   (0.666 vs 0.596 TOPIQ at 2.9 s). Foveation pays off for small and medium subjects.

## 6. Experiment: several focus objects per scene

**Question.** Foveated generation so far uses one focus region. Scenes often have several objects at different
scales ("two people talking on a bench in front, three children playing cricket far away"). Does today's mask
miss objects, does a per-object mask fix it, and does the LoRA (trained on one circle) need retraining?

**Plain explanation.**
- **Foveation** = full resolution only where it matters (the mask), half resolution everywhere else. The teammate's
  benchmark had one focus phrase per prompt ("a gold pocket watch").
- **Multi-object** = a prompt names several things that should all be sharp ("two people talking" near,
  "children playing cricket" far), each gets full-resolution tokens.
- **What the teammate's code already did with several phrases** (never tested): CLIPSeg makes one heatmap per
  phrase, the heatmaps are merged by taking the maximum, the merged map is normalized once and thresholded at 0.5.
  Problem: normalization is relative to the strongest phrase. A large near object scores high, so a small far
  object's weaker score falls below the threshold and it gets no high-res tokens.
- **What we changed (per-object merge, `merge_mode="per_prompt"`):** normalize and threshold each phrase's heatmap on
  its own, then take the union of the masks. Every object gets its own region. A small change in
  [localizer.py](src/semantic_foveation/localizer.py); the rest of the pipeline is untouched.
- **Also tested:** a 512² draft (far objects are tiny in a 256² draft) and the model's own text-to-image attention
  as the localizer instead of CLIPSeg (section 7).
- **Not changed:** the published foveated LoRAs (`random`, `bbox`, `saliency`), no retraining.

**How objects are scored.** OWLv2 (a detector independent of CLIPSeg) finds each object's box in the full-resolution
reference output. *Coverage* = share of that box inside the high-res mask; an object with < 50% coverage is
**missed**. Detail = TOPIQ / MUSIQ on a crop around each box, reported separately for near and far objects.

**What we ran.** 24 new scenes ([data/multi_object_24.csv](data/multi_object_24.csv)) × 14 methods, twice: at the old
t_switch 0.85 and at 0.95. Methods: Full HR 28/14, draft only, single focus (first object only), current merge
(max of heatmaps), current merge at the same token budget as per-object (control), **per-object merge**, per-object
with the `bbox` / `saliency` LoRAs, per-object on a 512² draft, attention mask on a 512² draft, all-full-res.
Script: [run_multi_object.py](scripts/run_multi_object.py).

**The masks.** Scene 202, "a golden retriever in the foreground, a small red kite in the distance":

| current merge (max of heatmaps) | per-object merge |
|---|---|
| ![](docs/report/assets/i1_202_mask_max.jpg) | ![](docs/report/assets/i1_202_mask_pp.jpg) |
| the kite gets no high-res tokens | the kite gets its own region |

**Missed objects** (coverage < 50%), run at t 0.85 (its reference layout is closest to the draft):

| method | near missed | far missed | HR area | latency |
|---|---|---|---|---|
| single focus (today's foveation) | 0% | **69%** | 29% | 4.09 s |
| current merge | **33%** | 29% | 29% | 4.09 s |
| current merge, same token budget | 0% | 10% | 41% | 4.53 s |
| per-object merge | 0% | 7% | 41% | 4.53 s |
| attention mask, 512² draft | 8% | **5%** | 31% | 5.36 s* |

**Detail on each object** (run at t 0.95):

| method | near TOPIQ | far TOPIQ | far MUSIQ | PickScore | latency |
|---|---|---|---|---|---|
| Full HR 28 steps | 0.675 | 0.635 | 50.9 | 22.22 | 11.15 s |
| Full HR 14 steps | 0.663 | 0.626 | 52.1 | 22.08 | 5.64 s |
| single focus | 0.559 | 0.531 | 47.2 | 21.97 | 4.09 s |
| current merge | 0.569 | 0.588 | 52.6 | 21.76 | 4.09 s |
| per-object merge | 0.572 | 0.602 | 53.9 | 21.75 | 4.54 s |
| per-object, `bbox` LoRA | 0.579 | 0.607 | 54.0 | 21.67 | 4.54 s |
| per-object, `saliency` LoRA | 0.601 | 0.597 | 53.1 | 21.69 | 4.54 s |
| per-object, 512² draft | 0.620 | **0.645** | 52.5 | 22.16 | 5.06 s |
| **attention mask, 512² draft** | 0.616 | **0.645** | 53.1 | **22.18** | 5.36 s* |
| all tokens full-res | 0.458 | 0.497 | 48.0 | 21.71 | 6.57 s |
| per-object at t 0.85 (run 1) | 0.317 | 0.281 | 29.2 | 21.43 | 4.53 s |

\* includes the attention probe's 0.44 s, which the first version of this report left out (section 7).

The kite in scene 202:

| Full HR 28 | single focus | per-object, t 0.85 | per-object, t 0.95 |
|---|---|---|---|
| ![](docs/report/assets/i1_202_kite_fullhr.jpg) | ![](docs/report/assets/i1_202_kite_single.jpg) | ![](docs/report/assets/i1_202_kite_pp085.jpg) | ![](docs/report/assets/i1_202_kite_pp095.jpg) |
| (different composition) | kite not rendered | blurry: Stage 2 adds no detail | sharp |

Scene 200, "two people talking on a park bench in the foreground, three children playing cricket far away":

| | Full HR 28 | single focus | per-object | attention, 512² draft |
|---|---|---|---|---|
| children playing cricket | ![](docs/report/assets/i1_200_cricket_fullhr.jpg) | ![](docs/report/assets/i1_200_cricket_single.jpg) | ![](docs/report/assets/i1_200_cricket_pp.jpg) | ![](docs/report/assets/i1_200_cricket_attn.jpg) |
| two people talking | ![](docs/report/assets/i1_200_people_fullhr.jpg) | ![](docs/report/assets/i1_200_people_single.jpg) | ![](docs/report/assets/i1_200_people_pp.jpg) | ![](docs/report/assets/i1_200_people_attn.jpg) |

Denoising step by step (left Full HR 28 steps, right ours: draft, then mask, then foveated refinement):
[scene 202 video](docs/report/assets/v_202_idea1.mp4), [scene 200 video](docs/report/assets/v_200_idea1.mp4).

**What it shows.**
1. **Covering every object matters**: single focus leaves 69% of far objects unrefined; multi-region raises far-object
   detail from 0.531 to 0.602 (MUSIQ 47.2 → 53.9).
2. **With t 0.95, multi-region reaches Full-HR detail on far objects** (0.60–0.645 vs 0.635) at 4.5–5.4 s vs
   5.6 s (Full HR 14) and 11.2 s (Full HR 28).
3. **The token budget matters more than the merge rule**: the current merge with the same budget does almost as well
   (0.592 vs 0.602, CIs overlap). The fix is "enough tokens for every object".
4. **No retraining needed**: the three published LoRAs perform the same on multi-region masks (0.597–0.607).
5. **Cost**: 2–3 objects need 31–41% of the image at full resolution, so the speedup over equal-step Full HR is
   modest here (1.15–1.25×).
6. **Weak spots**: near objects stay below Full HR (0.57–0.62 vs 0.66–0.675 TOPIQ), and the 256² per-object version has
   a lower whole-image PickScore than Full HR 14 (21.75 vs 22.08); only the 512²-draft versions match it. These runs
   used 14 refine steps, not the faster 7-step default.

## 7. Experiment: the model's own attention as the localizer

**Question.** CLIPSeg has never seen our generator. The generator already links each prompt word to image regions
through attention. Can that replace CLIPSeg?

**The earlier approach (teammate's pipeline).** Stage 1 makes the draft, then a separate model, **CLIPSeg** (a CLIP
model with a small segmentation head, trained on real photos), looks at the draft and the focus phrase ("a red kite")
and outputs a heatmap. The heatmap is thresholded at 0.5 and dilated by 2 blocks to make the mask. CLIPSeg is
external: an extra model in memory, it sees the draft at its own low input resolution, and it has never seen this
generator's images.

**What we did.** While the generator makes the draft, it already decides where each word of the prompt goes: in every
attention layer, each image token attends to the text tokens. We added a read-only probe
([attn_probe.py](src/semantic_foveation/attn_probe.py)) that hooks every attention layer (5 double-stream + 20
single-stream) at every draft step. For each image token it recomputes the attention probabilities
(softmax(Q·Kᵀ/√d), the model's own fused attention does not expose them) and sums the probability mass on the text
tokens of each object's words (content words matched in the prompt, e.g. "a balloon vendor" → "vendor … balloons";
prompt branch only). The maps are averaged over all steps and layers into one heatmap per object, then the same
per-object threshold and dilation as CLIPSeg turn them into the mask. The images are unchanged; only the mask
source differs. This was run on the 512² draft (`ours_attn_df2`).

**How we compared.** *Pointing game*: is the heatmap's peak inside the object's OWLv2 box? Then the final images:
missed objects and detail, as in section 6.

| | the generator's attention | CLIPSeg |
|---|---|---|
| far red kite (scene 202) | ![](docs/report/assets/loc_202_kite_attn.jpg) | ![](docs/report/assets/loc_202_kite_clipseg.jpg) |
| scarecrow (scene 219) | ![](docs/report/assets/loc_219_scarecrow_attn.jpg) | ![](docs/report/assets/loc_219_scarecrow_clipseg.jpg) |

**Pointing game, like for like** (same 512² draft, same reference boxes, 54 objects; "wins" = objects where only one
of the two finds the object; sign test):

| reference boxes from | | attention | CLIPSeg | attention wins | CLIPSeg wins | p |
|---|---|---|---|---|---|---|
| run 1 (t 0.85) | far (42) | **90%** | 76% | 6 | 0 | 0.03 |
| | near (12) | 75% | 50% | 4 | 1 | 0.38 |
| | all (54) | **87%** | 70% | 10 | 1 | **0.012** |
| run 2 (t 0.95) | all (54) | **72%** | 48% | 14 | 1 | **0.001** |

CLIPSeg on the 256² draft (the default pipeline) scores 79% far / 75% near, but against slightly different reference
boxes (those of the 256²-draft output), so it is not a strict pair; attention vs CLIPSeg-256² is 6 wins to 1 there
(p = 0.13, not significant). CLIPSeg gets *worse* on the sharper 512² draft; attention does not.

**Final images, same 512² draft, CLIPSeg mask vs attention mask** (t 0.95):

| | far TOPIQ | near TOPIQ | far missed | near missed | high-res area | latency |
|---|---|---|---|---|---|---|
| CLIPSeg per-object | 0.645 | 0.620 | 14% | 17% | 34% | 5.06 s |
| attention | 0.645 | 0.616 | **7%** | **8%** | **31%** | 4.92 s + 0.44 s probe = **5.36 s** |

\* **Correction:** the latency first reported for the attention mask (4.92 s) left out the probe. The probe runs a
second, untimed copy of the draft in the script; its measured cost is 0.44 s per image (all 25 layers × 14 steps),
so the real latency is 5.36 s.

**What it shows.**
1. **Attention is a better localizer than CLIPSeg on the same draft** (10 wins to 1, p = 0.012; 14 to 1 in run 2),
   especially for far objects.
2. In the final images it **misses fewer objects** with fewer high-res tokens, at **equal detail** (the detail
   gain over the 256² pipeline comes from the 512² draft, not from attention). How many fewer depends on the run:
   far missed 7% vs 14% in the t 0.95 table above, but 5% vs 7% (near 8% vs 17%) on the t 0.85 run, whose layout
   stays closest to the draft the masks were made from. Quote the t 0.85 numbers (the slides do).
3. **It is slower today** (+0.44 s, more than CLIPSeg's 0.02 s), because the probe recomputes attention in all 25
   layers at all 14 steps.
4. **Prior work.** Reading cross-attention as a localization map is known (Prompt-to-Prompt, DAAM for U-Nets;
   ConceptAttention for Flux-style DiTs). The new part is using it *inside the loop* to place the foveation mask, so
   no external segmenter is needed.

**What remains before it is a main paper claim.**
1. **Pick 2–3 layers and a few early steps, offline (no GPU).** The full maps are saved
   (`arrays/<scene>.npz → probe_maps`, shape steps × layers × objects × 32 × 32, both runs). Score every layer and step
   by the pointing game; choose on half the scenes, check on the other half. If 2–3 layers suffice, the probe cost
   drops from 0.44 s to ~0.05 s, and if early steps suffice the mask is ready before the draft ends.
2. **One short GPU run (~1 h):** time the cheap probe inside the real pipeline (no untimed copy); test it on the
   60 single-object prompts and on the default 256² draft (attention was only tested on 512² drafts and multi-object
   scenes).
3. **More seeds** (e.g. 3 per scene) for the multi-object numbers; 54 objects × 1 seed is small.

Without these, it fits the paper as a **secondary result**: "the generator's own attention localizes objects better
than CLIPSeg on the same draft (87% vs 70%, p = 0.012) and misses fewer objects; a cheaper probe is future work."

## 8. Experiment: 2K detail at 1K cost (negative)

**Question.** Instead of "same image faster", "better image at the same cost": a 2048² image with true 2K detail on
the objects and a native-quality 1024² periphery, for about the cost of a standard 1K image.

**What we ran.** 24 scenes × Full 2K 28 steps (reference), Full 2K 14 (10 scenes), 1K + bicubic ×2, 1K + Real-ESRGAN ×2,
and ours at 2K (512² draft, mask, Stage 2 on 128×128 tokens, t 0.95). Script: [run_hires2k.py](scripts/run_hires2k.py).

| | focus TOPIQ | periphery TOPIQ | PickScore | latency |
|---|---|---|---|---|
| Full 2K, 28 steps | 0.541 | 0.400 | 22.37 | 59.4 s |
| 1K + bicubic | 0.381 | 0.332 | 22.68 | 11.2 s |
| **1K + Real-ESRGAN** | **0.556** | **0.446** | 22.62 | **11.6 s** |
| ours at 2K | 0.388 | 0.329 | 22.26 | 13.3 s |

Ours − 1K + Real-ESRGAN: −0.168 [−0.207, −0.129] focus TOPIQ.

| Full 2K | 1K + Real-ESRGAN | 1K + bicubic | ours at 2K |
|---|---|---|---|
| ![](docs/report/assets/i3a_003_cat_full2k.jpg) | ![](docs/report/assets/i3a_003_cat_sr.jpg) | ![](docs/report/assets/i3a_003_cat_bicubic.jpg) | ![](docs/report/assets/i3a_003_cat_ours.jpg) |

**Verdict: did not work.** Ours at 2K is no better than a bicubic-upscaled 1K image and slower than a 1K image with
a super-resolution model. A 2-image check before the full run looked fine (a large portrait was sharp), which is why
the full run went ahead; small subjects came out soft. Likely causes: the high-res region starts from a 512² draft
upsampled 4×, and the LoRA was trained at 1K. **For the paper: keep the claim at 1K; any high-resolution claim has to
beat "1K + super-resolution".**

## 9. Experiment: single pass "look, then focus" (negative)

**Question.** Generate once instead of twice: denoise the whole image at 512² ("glance"), find the objects
mid-generation from the model's current estimate, switch only those regions to full resolution, and finish. The
periphery is never regenerated. Method: `SemanticFoveatedPipeline.run_single_pass`.

| what the model "sees" when it switches (estimate + mask) | single pass result | two-stage result |
|---|---|---|
| ![](docs/report/assets/i3b_200_preview_mask.jpg) | ![](docs/report/assets/i3b_200_sp.jpg) | ![](docs/report/assets/i3b_200_ts.jpg) |

| 54 scenes | focus TOPIQ | PickScore | latency |
|---|---|---|---|
| Full HR 14 | 0.675 | 22.11 | 5.63 s |
| two-stage, t 0.95, draft 14 | 0.611 | 21.93 | 3.94 s |
| two-stage, t 0.95, draft 5 | 0.586 | 21.90 | 3.34 s |
| single pass, switch at 0.95 | 0.580 | 21.97 | 3.54 s |
| single pass, switch at 0.90 | 0.504 | 21.72 | 3.67 s |
| single pass, attention mask | 0.485 | 21.53 | 3.97 s |

Single pass at 0.95 − two-stage with a 5-step draft: −0.006 [−0.043, +0.029].
[Video: two-stage vs single pass](docs/report/assets/v_200_idea3b.mp4).

**Verdict: did not work.** It matches the cheaper two-stage variant in quality but is slower, failing the rule set in
advance. The review had predicted this: most of the compute is in the refinement, and a short draft already removes
most of the wasted draft work.

## 10. Earlier: shorter text padding (dropped)

The DiT processes 512 text tokens (mostly padding) at every step. Keeping fewer is 1.1–1.25× faster but changes the
image: the model was trained with 512-token padding, and the padding tokens act as extra attention context.

| 512 tokens (current) | 128 tokens | real length (~34) |
|---|---|---|
| ![](docs/report/assets/e1_007_pad512.jpg) | ![](docs/report/assets/e1_007_pad128.jpg) | ![](docs/report/assets/e1_007_trimmed.jpg) |

The goat shrinks as the padding shortens. Image change vs 512 tokens: 13–16 dB PSNR (identical reruns: ≥ 25 dB).

## 11. All ablations in one table

| ablation | where | effect |
|---|---|---|
| t_switch 0.85 → 0.95 | sections 4–6, 9 | focus detail ×1.8 at equal cost (largest effect found); layout drifts from the draft, object changes on ~5 of 60 scenes |
| draft 14 → 5 steps | section 5 | −0.6 s, −0.02 TOPIQ |
| refine 14 → 7 steps | section 5 | −1.2 s, no measurable detail loss |
| foveated vs all tokens full-res | sections 5, 6 | foveated has more detail (0.685 vs 0.471) and is 2.4× faster |
| single focus → every object | section 6 | far objects missed 69% → 7%; far TOPIQ 0.531 → 0.602 |
| max merge → per-object merge | section 6 | misses down, but equal-budget max merge does almost as well |
| `random` vs `bbox` vs `saliency` LoRA | section 6 | no difference on multi-region masks |
| 256² → 512² draft | section 6 | far TOPIQ 0.602 → 0.645, +0.5 s |
| CLIPSeg → the model's attention | sections 6, 7 | same 512² draft: pointing 70% → 87% (far 76% → 90%), 10 wins to 1, p = 0.012; +0.44 s probe |
| 512 → fewer text tokens | section 10 | faster but changes the image; dropped |
| two-stage → single pass | section 9 | equal quality, slower; dropped |
| 1K → 2K target | section 8 | no 2K detail; 1K + Real-ESRGAN wins; dropped for now |

## 12. Engineering notes

- **Out of memory on the host.** A 31-minute run was killed at scene 39 of 54 (the cgroup's 31 GB RAM limit; the text
  encoder alone keeps ~8 GB in RAM). Every scene is saved as it finishes, so a restart skips finished scenes. Long
  steps now run in chunks of 12 scenes, each a fresh process (`--max_new_scenes`, `chunked` in
  [session.sh](scripts/session.sh)), plus `MALLOC_ARENA_MAX=2`. No further kills.
- **pyiqa's TOPIQ needs `facexlib`**; **PickScore** broke on transformers 5 (`get_image_features` returns an object);
  both fixed.
- **Windows line endings** in an edited shell script stopped a launch; scripts are now written with LF.
- **Pull script bug**: a quick CSV-only pull moved the "last pulled" timestamp, so some images were skipped; fixed, and
  a full re-pull confirmed local and remote image counts match.
- **CPU dry runs**: every script was tested on the laptop with a fake generator and the real evaluators
  (`SFD_FAKE_PIPE=1`) before renting the GPU; a 10-minute GPU smoke test then covered the parts that need the model.
- GPU time: about 5 h on one RTX 5090, including setup, the smoke test and the fixes above.

## 13. Limitations

- **No-reference metrics.** TOPIQ/MUSIQ judge crops without a ground truth, and different methods produce different
  images. No human study yet.
- **One seed per prompt**, 60/12/24 prompts. Confidence intervals are shown everywhere, but small effects (e.g. merge
  rules) stay inconclusive.
- **Coverage depends on the reference layout.** At t 0.95 the final image drifts further from the draft, so coverage
  numbers are lower in that run (ranking unchanged).
- **All tokens full-res is much worse than foveated** inside our pipeline (0.47 vs 0.69). Possible reasons: the
  foveated LoRA is used outside the mixed-resolution setting it was trained for, or the refinement with all tokens
  drifts more from the draft. Not yet explained; it should be understood before it is claimed in the paper.
- **Faithfulness to the draft is not measured.** At t 0.95 the output can differ from the draft, and on a few scenes
  the object itself changes (pocket watch, section 4). The detail metrics do not see this.
- **Large subjects** benefit little (big masks).
- Latency is for one GPU type (RTX 5090), batch size 1, no compilation.

## 14. Next steps

1. Make t_switch 0.95, draft 14, refine 7 the default everywhere (benchmark scripts still default to 0.85), after
   measuring draft → output drift at 0.85 / 0.90 / 0.95 and testing a "focus at 0.95, background tied to the draft"
   variant (section 4).
2. Attention localizer: pick 2–3 layers and steps from the saved maps, so it costs almost nothing, then make it the
   default (no CLIPSeg).
3. Shrink multi-object masks: one blob per instance, dilation scaled to object size, token budget per object.
4. Explain the all-full-res result (section 13).
5. Compare with RALU (CVPR 2026), the closest published spatial acceleration.
6. 2K only with a different design (1024² draft, or 1K → 2K cascade), and only if it can beat 1K + super-resolution.

## 15. Reproduce

```bash
# laptop (Git Bash, repo root): copy code to a fresh Vast "PyTorch NGC" RTX 5090, 64 GB disk
tar --exclude=.git --exclude=outputs --exclude=.venv --exclude=models -czf - . | ssh -p PORT root@HOST 'mkdir -p /root/sfd && tar -xzf - -C /root/sfd'
# box
cd /root/sfd && bash scripts/vast_setup.sh                    # installs, checks torch, downloads ~25 GB of models
bash scripts/session.sh smoke                                 # ~10 min, every script on one scene
bash scripts/session.sh idea1 idea1_t095 idea2 idea2_extra idea3a idea3b videos
# laptop
bash scripts/pull_results.sh PORT HOST                        # results into outputs/experiments/
.venv/Scripts/python.exe scripts/make_report_assets.py        # figures + numbers for this report
```

Each experiment folder has `viewer.html` (all methods side by side, synced zoom, mask overlays, per-object scores),
`summary.md`, `results.csv`, `config.json` and a code snapshot. The speed-vs-quality curves are in
`outputs/experiments/2026-11-22_idea2_pareto/speed_vs_quality.html`.
