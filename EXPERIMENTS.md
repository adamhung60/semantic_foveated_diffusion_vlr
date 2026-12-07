# Experiment log: Semantic Foveated Diffusion

The single record of every experiment: what we asked, how we ran it, what came out, and what we decided.
Update it after **every** GPU step, so a lost session never loses results.

- Raw results live in `outputs/experiments/<date>_<name>/` (gitignored, on the laptop). Each folder has
  `viewer.html` (open in a browser), `summary.md`, `results.csv`, images, masks, arrays, videos, the exact
  config and a code snapshot. Layout: see [src/semantic_foveation/expkit.py](src/semantic_foveation/expkit.py).
- Small copies of key tables go into the Results sections below.

## Status

| # | Experiment | Status | Date | Folder | Headline |
|---|---|---|---|---|---|
| E0 | Teammate baselines (small / large benchmarks) | done | before 2026-11 | `results/*.csv` | ours 3.2× faster than Full HR 28; less focus detail than Full HR |
| E1 | Text-padding trim (512 → 128 / 64 / real length) | done, **dropped** | 2026-11-19 | `outputs/text_padding*` | 1.1–1.25× faster but changes images (object shrinks) |
| 1 | Multi-object foveation | **done** (runs at t 0.85 and 0.95) | 2026-11-22 | `2026-11-22_idea1_multi_object*` | multi-region reaches Full-HR detail on far objects at t 0.95; attention mask + 512² draft best; no retraining |
| 2 | Speed-vs-quality curves (honest baselines) | **done** | 2026-11-22 | `2026-11-22_idea2_pareto(_extra)` | below ~3 s ours beats Full HR (equal detail, +0.5–1.0 PickScore); Full HR 10+ has the higher ceiling |
| 3A | 2K detail at ~1K cost | **done, negative** | 2026-11-22 | `2026-11-22_idea3a_hires2k*` | ours at 2K ≈ bicubic-upscaled 1K; 1K + Real-ESRGAN wins and is faster |
| 3B | Single pass "look, then focus" | **done, stopped** | 2026-11-22 | `2026-11-22_idea3b_single_pass` | equals 5-step-draft two-stage in quality but slower; dropped |

CPU dry runs (2026-11-20) used a fake generator (synthetic images) with the real CLIPSeg, OWLv2, pyiqa, CLIP and Qwen3
tokenizer: every script, CSV, summary, viewer and the curves page work end to end. Not yet exercised: the real DiT
paths that are new (attention probe hooks, `run_single_pass`, 2048² generation, trajectory videos): the GPU smoke
step covers them in ~10 min before any full run.

## How to run a session

1. **Rent:** Vast.ai, template **PyTorch NGC** (CUDA 13; *not* "PyTorch (Vast)", which is CUDA 12.4 and too
   old for the 5090), 1× RTX 5090, **64 GB disk**, SSH. Our key is in the Vast account.
2. **Copy code** (laptop, Git Bash, repo root):
   `tar --exclude=.git --exclude=outputs --exclude=.venv --exclude=models --exclude=__pycache__ -czf - . | ssh -i ~/.ssh/vastai_ed25519 -p PORT root@HOST 'mkdir -p /root/sfd && tar -xzf - -C /root/sfd'`
3. **Setup** (box): `cd /root/sfd && bash scripts/vast_setup.sh` (installs, checks torch is untouched, downloads all
   models (~25 GB), prints OK/FAIL per model).
4. **Run** (box, detached): `setsid nohup bash scripts/session.sh smoke > /root/session_smoke.log 2>&1 < /dev/null &`,
   then the steps: `idea1 gate` → look at the gate → `idea3a idea3b idea2 videos`. Steps resume after a crash.
5. **Pull** (laptop): `bash scripts/pull_results.sh PORT HOST --light` while running (seconds),
   `bash scripts/pull_results.sh PORT HOST` after each step (images too). `--png` adds lossless PNGs.
6. **Destroy** the instance (not just stop) when done.

Known infra facts: the instance may have only ~31 GB RAM (the foveated DiT is now built directly in bf16 and LoRAs are
cached as low-rank factors on the GPU, both fixes from 2026-11-19); DiffSynth is installed with `--no-deps` to keep
NVIDIA's torch; set `DIFFSYNTH_DOWNLOAD_SOURCE=HuggingFace`.

CPU dry run of any script (no GPU, synthetic images, real evaluators):
`SFD_FAKE_PIPE=1 .venv/Scripts/python.exe scripts/run_multi_object.py --device cpu --smoke --no_pickscore --exp_root <tmp>`

## Method and cost model (for reading the numbers)

Stage 1 draft 256² (16×16 tokens, 14 steps) → CLIPSeg mask on a 32×32 block grid (threshold 0.5, dilation 2) →
Stage 2: re-encode, re-noise to t_switch (0.85; 0.95 for large subjects), 14 mixed-resolution steps with CRPA attention
and the `fov_random` LoRA (focus full-res, periphery half-res) → soft blend. CFG 4 with a "blurry…" negative prompt
(two model passes per step). Text is padded to 512 tokens.

Cost ≈ 0.097 ms per token-step on the 5090 (text tokens count). Draft ≈ 14 × 768 = 10.8k token-steps (~25%),
refine ≈ 14 × ~2.1k = 29.6k (~75%). Full HR 28 ≈ 129k, Full HR 14 ≈ 64.5k.

---

## E0. Teammate baselines (before this log)

Small-object benchmark (60 prompts) and large-subject set (12), from `results/benchmark_metrics.csv`,
`results/large_subject_metrics.csv`, `results/timing.csv` (teammate's GPU):

| set | method | latency s | focus CLIP | focus CLIP-IQA | focus HF | Stage-2 tokens |
|---|---|---|---|---|---|---|
| small | full_hr (28 steps) | 13.99 | 29.93 | 0.569 | 16642 | 4096 |
| small | ours | 5.82 | 29.94 | 0.456 | 2109 | 1450 |
| small | naive (no foveated LoRA) | 5.45 | 30.21 | 0.400 | 2068 | 1450 |
| small | lr_draft | 1.11 | 29.27 | 0.380 | 582 | 0 |
| large | full_hr | 14.13 | 29.64 | 0.577 | 6668 | 4096 |
| large | ours | 8.26 | 30.25 | 0.574 | 2430 | 2705 |

Timing benchmark: full_hr 12.57 s vs ours 3.88 s (3.2×).

**Notes:** semantic correctness (focus CLIP) matches Full HR, but focus **detail is clearly lower** on small objects
(CLIP-IQA 0.456 vs 0.569, HF energy 8× lower). The comparison is also against 28-step Full HR while ours uses
14 + 14 steps; against Full HR at 14 steps the speedup is only ~1.66× (our 5090 measurement). Idea 2 settles both.

## E1. Text-padding trim (2026-11-19), dropped

**Question:** the DiT processes 512 text tokens (mostly padding) at every step; can we keep fewer?
**Setup:** 8 small-object prompts, RTX 5090, modes 512 (current) / 128 / 64 / trimmed (~34 real tokens).
`scripts/compare_text_padding.py`, results `results/text_padding_comparison.csv`, `results/text_padding_pad128_pad64.csv`,
images `outputs/text_padding*/`, viewer `outputs/compare_text_padding.html`.

| text tokens | ours s | Full HR 28 s | speedup vs 28 / vs 14 | PSNR vs 512 |
|---|---|---|---|---|
| 512 | 3.38 | 11.09 | 3.28× / 1.66× | — |
| 128 | 2.65 | 9.80 | 3.69× / 1.87× | ~16 dB |
| 64 | 2.67 | — | 3.64× / 1.84× | ~15 dB |
| ~34 (trimmed) | 2.81 | — | 3.45× / 1.75× | ~13 dB |

Run-to-run noise with identical settings: PSNR ≥ 25 dB, so the 13–16 dB changes are real.
**Decision:** dropped. The model was trained with 512-token padding (padding tokens act as extra attention context);
shorter padding changes the image (e.g. the goat in id 7 gets smaller). Not a free speedup.

---

## Session log

**Session 1. 2026-11-22 (box clock, UTC). Vast RTX 5090 32 GB, 31 GB RAM, 80 GB disk, NGC torch 2.14.0a0 (nv26.08), transformers 5.24.**
- Setup OK except pyiqa TOPIQ, which needs `facexlib` (installed `--no-deps`; added to `vast_setup.sh`).
- Smoke run 1: idea 1 crashed in PickScore (transformers 5 `get_image_features` returns an object), fixed by using the
  full forward's `image_embeds`/`text_embeds`. Smoke run 2: all 5 steps rc=0 (00:04–00:10). Attention probe records
  25 layers (5 double + 20 single stream); trajectory video written.
- 00:11 started `idea1` then `gate`. 00:47 `idea1_t095` (re-run at t_switch 0.95 after the idea-1 finding), then `idea3b`.
- 00:46 queue launch failed: `session.sh` had been saved with CRLF line endings by a Windows-side edit (fixed: LF).
- 01:49 `idea3b` **OOM-killed** (cgroup oom_kill, rc 137) at scene 39/54 after ~31 min: host RAM grows slowly over a
  long run (baseline RSS ~13 GB, of which ~8 GB is the text encoder on the CPU). Fix: steps now run in chunks of 12 new
  scenes, each a fresh process (`--max_new_scenes`, `chunked` in `session.sh`), plus `MALLOC_ARENA_MAX=2`. Resume
  kept scenes 1–38. 01:53 queue restarted: `idea3b` (rest) → `idea3a` → `idea2` → `videos`.

## Session 1 plan

Order: setup (~15 min) → smoke (~10) → **idea1** (~25) → **gate** (~5, we look) → **idea3a** (~35) →
**idea3b** (~30) → **idea2** (~80) → **videos** (~10). About 3.5 h of GPU time. Pull after every step.

Shared evaluation (fixed before running): crops use **OWLv2** boxes (a different model family from CLIPSeg, which picks our
mask, so the evaluation is not biased toward ours). Crop metrics: TOPIQ-NR, MUSIQ (pyiqa), CLIP-IQA, high-frequency
energy, focus CLIP, OWLv2 detection score. Whole image: PickScore, CLIP score. LPIPS where a same-layout reference
exists. 95% bootstrap CIs everywhere. Code: [eval_plus.py](src/semantic_foveation/eval_plus.py).

## Idea 1. Multi-object foveation

**Question:** scenes with 2–3 focus objects at different scales (e.g. two people talking in front, kids playing cricket
far away). Does today's mask miss secondary/far objects, does a per-object mask fix it, and does the single-circle
`fov_random` LoRA still work with several regions (i.e. do we need retraining)?

**Data:** 24 scenes, `data/multi_object_24.csv`: 12 near+far, 6 two-far, 6 three-object. Scene 200 is the
cricket example. **Script:** [scripts/run_multi_object.py](scripts/run_multi_object.py).

**Methods:** full_hr_28, full_hr_14, lr_draft, ours_single (first object only = single-focus foveation),
ours_max (current merge), ours_max_matched (current merge with the same HR budget as ours_pp: equal-budget control),
**ours_pp** (per-object merge), ours_pp_t095, ours_pp_bbox / ours_pp_saliency (other published LoRAs; `bbox` was trained
on the union of all detected boxes, i.e. multi-region masks), ours_pp_df2 (512² draft), ours_attn_df2 (mask from the
DiT's own attention), ours_fullmask(_df2) (all tokens full-res: best case and layout reference).

**Metrics:** per object: coverage (fraction of its OWLv2 boxes, found on the full-mask output with the same layout,
inside the HR mask; not CLIPSeg, which would make per-object coverage 100% by construction), centre hit, crop
quality, LPIPS to the full-mask crop, detection score. Per scene: tokens, latency, PickScore. Localization rows
(`loc_*`): pointing game of CLIPSeg (256² / 512² draft) vs DiT attention.

**Decision rules:**
- per-object far coverage ≥ 0.8 **and** far-object quality close to ours_fullmask → multi-region works without retraining;
  next: instance-aware masks + size-scaled dilation (multi-object step 2).
- coverage good but quality poor → the LoRA is the bottleneck: if ours_pp_bbox is better, switch LoRA; else retrain
  on multi-blob masks (`src/diffsynth_fov/loss.py`).
- coverage poor even per-object → the localizer is the bottleneck: compare df2 and attention rows; next: detector masks.
- ours_pp must beat ours_max_matched, otherwise the gain is just "more tokens".

**Results (run 1, t_switch 0.85, 2026-11-22, `outputs/experiments/2026-11-22_idea1_multi_object/`, 24 scenes / 54 objects):**

Missed objects (coverage < 0.5) and HR area:

| method | near missed | far missed | HR area | latency s |
|---|---|---|---|---|
| ours_single | 0% | **69%** | 0.29 | 4.09 |
| ours_max (current) | **33%** | 29% | 0.29 | 4.09 |
| ours_max_matched | 0% | 10% | 0.41 | 4.53 |
| ours_pp | 0% | 7% | 0.41 | 4.53 |
| ours_attn_df2 | 8% | **5%** | 0.31 | 4.92 (+0.44 probe = 5.36) |

Focus detail (TOPIQ-NR on object crops) and whole-image PickScore:

| method | near TOPIQ | far TOPIQ | far MUSIQ | PickScore | latency s |
|---|---|---|---|---|---|
| full_hr_28 | 0.675 | 0.635 | 50.9 | 22.22 | 11.15 |
| full_hr_14 | 0.663 | 0.626 | 52.1 | 22.08 | 5.64 |
| lr_draft | 0.297 | 0.260 | 26.1 | 21.56 | 0.84 |
| ours_pp (t 0.85) | 0.317 | 0.281 | 29.2 | 21.43 | 4.53 |
| ours_fullmask (t 0.85) | 0.287 | 0.247 | 25.4 | 21.53 | 6.57 |
| **ours_pp_t095** | **0.595** | **0.606** | **54.9** | 21.75 | 4.53 |
| ours_pp_df2 | 0.487 | 0.503 | 46.1 | 22.06 | 5.05 |
| ours_attn_df2 | 0.518 | 0.510 | 46.9 | 22.11 | 4.92 (+0.44 probe = 5.36) |

LoRAs at t 0.85: random 0.281, bbox 0.277, saliency 0.270 far TOPIQ (no difference). Pointing game (far objects):
CLIPSeg 256² draft 0.79, CLIPSeg 512² draft 0.76, **DiT attention 0.90**.

**Findings:**
1. The current max-merge misses objects: 33% of near and 29% of far objects get < 50% coverage; single-focus misses 69%
   of far objects. Per-object merge cuts misses to 0% / 7%, **but the equal-budget control does almost as well
   (0% / 10%)**: the fix is mainly "enough tokens for every object"; the specific merge rule matters less.
2. **At t_switch 0.85 Stage 2 adds almost no detail**: focus quality ≈ the blurry draft (TOPIQ 0.28 vs draft 0.26 vs
   Full HR 0.63); even all-full-res (fullmask) does not help. **At t_switch 0.95, same cost, detail ≈ Full HR**
   (0.61 vs 0.63; far MUSIQ 54.9 > Full HR 28's 50.9). Explains E0's low small-object detail (teammate used 0.85
   for small, 0.95 for large). Masks and LoRAs cannot matter until Stage 2 actually adds detail.
3. The DiT's own attention localizes far objects better than CLIPSeg (pointing 0.90 vs 0.76–0.79) and gives the
   fewest misses with fewer tokens than per-object CLIPSeg.
4. Multi-object scenes need more tokens: ours ≈ 4.5 s vs Full HR 14 at 5.6 s (1.24×), vs Full HR 28 (2.5×).
   Some scenes (207, 218) are as slow as Full HR 14.
5. LoRA comparison inconclusive (measured where Stage 2 adds no detail). Re-run at 0.95 → run 2.

**Decisions:** re-run Idea 1 at t_switch 0.95 (run 2); 3A uses 0.95 everywhere; Idea 2 sweeps 0.95 (0.85 kept as
the old-default reference); 3B adds two-stage baselines at 0.95.

**Results (run 2, t_switch 0.95, 2026-11-22, `outputs/experiments/2026-11-22_idea1_multi_object_t095/`):**

| method | near TOPIQ | far TOPIQ | far MUSIQ | PickScore | far missed | latency s |
|---|---|---|---|---|---|---|
| full_hr_28 | 0.675 | 0.635 | 50.9 | 22.22 | — | 11.15 |
| full_hr_14 | 0.663 | 0.626 | 52.1 | 22.08 | — | 5.64 |
| ours_single | 0.559 | 0.531 | 47.2 | 21.97 | 69% | 4.09 |
| ours_max | 0.569 | 0.588 | 52.6 | 21.76 | 41% | 4.09 |
| ours_max_matched | 0.577 | 0.592 | 52.6 | 21.78 | 12% | 4.54 |
| ours_pp (random LoRA) | 0.572 | 0.602 | 53.9 | 21.75 | 12% | 4.54 |
| ours_pp_bbox | 0.579 | 0.607 | 54.0 | 21.67 | 12% | 4.54 |
| ours_pp_saliency | 0.601 | 0.597 | 53.1 | 21.69 | 12% | 4.54 |
| ours_pp_df2 | 0.620 | **0.645** | 52.5 | 22.16 | 14% | 5.06 |
| **ours_attn_df2** | 0.616 | **0.645** | 53.1 | **22.18** | **7%** | 4.92 (+0.44 probe = 5.36) |
| ours_fullmask | 0.458 | 0.497 | 48.0 | 21.71 | — | 6.57 |
| ours_fullmask_df2 | 0.553 | 0.595 | 50.2 | 21.96 | — | 7.34 |

Pointing game (far): DiT attention 0.71, CLIPSeg 256² 0.69, CLIPSeg 512² 0.48. (Lower than run 1 because the reference
boxes come from the 0.95 full-mask output, whose layout drifts further from the draft; the ranking holds.)

**Findings (run 2):**
1. With a re-noise level that actually adds detail, **multi-region foveation reaches Full-HR detail** on far objects
   (0.60–0.645 vs 0.63) at 4.5–5.4 s vs 5.6 s (Full HR 14) and 11.2 s (Full HR 28).
2. **Multi-region beats single-focus** on far-object detail: 0.531 → 0.602 TOPIQ, 47.2 → 53.9 MUSIQ (single focus
   leaves 69% of far objects uncovered).
3. The merge rule matters little at equal budget (max_matched 0.592 vs pp 0.602, CIs overlap); budget matters.
4. **No retraining needed:** random / bbox / saliency LoRAs are equivalent (0.597–0.607 far).
5. Foveation does not cost detail; it gains it: ours_pp 0.602 vs all-full-res 0.497 at the same draft.
6. **Best configuration: DiT-attention mask on a 512² draft** (no CLIPSeg): far TOPIQ 0.645 (≥ Full HR 28),
   PickScore 22.18 (≈ Full HR 28, > Full HR 14), fewest missed far objects (7%), 4.92 s **excluding the 0.44 s probe (5.36 s real)**.
7. Speed on multi-object scenes is modest vs equal-step Full HR (1.15–1.25×) and ~2.3× vs Full HR 28: masks for
   2–3 objects cover ~31–41% of the image.

**Next for multi-object:** attention mask + 512² draft as the default; instance-level masks and size-aware budgets to
shrink the HR area; per-object strength.

### Attention localizer: post-hoc check (2026-11-22, no GPU)

- **Latency correction:** `ours_attn_df2` latency (4.92 s) excludes the probe; the script runs a second, untimed probed
  copy of the draft. Measured `probe_overhead_s` = 0.44 s (all 25 layers × 14 steps) → real **5.36 s** (CLIPSeg mask on
  the same draft: 5.06 s).
- **Like-for-like pointing game** (same 512² draft, same reference boxes; sign test on objects where only one wins):
  run 1 all 54 objects attention 87% vs CLIPSeg 70%, 10 wins to 1, p = 0.012 (far 90 vs 76%, 6–0; near 75 vs 50%,
  4–1); run 2 72% vs 48%, 14 to 1, p = 0.001. Attention vs CLIPSeg on the 256² draft (different reference boxes):
  6 to 1, p = 0.13, not significant. The earlier "90% vs 76–79%" mixed both comparisons.
- **Final images, same 512² draft** (t 0.95): equal far detail (0.645 both), missed far 7% vs 14%, near 8% vs 17%,
  high-res area 31% vs 34%.
- **Prior work:** attention-as-localization is known (Prompt-to-Prompt, DAAM; ConceptAttention for Flux DiTs). Our
  claim is only its use in the loop to place the foveation mask, replacing CLIPSeg.
- **To do:** (1) offline layer/step selection from `arrays/*.npz → probe_maps` [14, 25, objects, 32, 32], split
  scenes in half to choose/check; (2) ~1 h GPU: cheap probe timed inside the pipeline, on the 60 single-object prompts
  and on 256² drafts; (3) more seeds.

## Idea 2. Speed-vs-quality curves (honest baselines)

**Question:** is ours better than Full HR at **every** speed, not just against 28-step Full HR? Which step split is best?
How much of the speedup is foveation vs the two-stage design?

**Data:** 60 small-object + 12 large-subject prompts. **Script:** [scripts/run_pareto.py](scripts/run_pareto.py),
curves via [scripts/make_curves.py](scripts/make_curves.py) → `speed_vs_quality.html`.

**Methods:** full_hr_{10,14,20,28}; full_512_up (512² generation upscaled); ours with draft {5,14} × refine {7,10,14};
ours_fullmask (14+14, all tokens full-res). Latency = median of 3 runs on the first 8 prompts.

**Primary metrics (fixed in advance):** focus-crop TOPIQ-NR and whole-image PickScore. Secondary: MUSIQ, CLIP-IQA,
focus CLIP, detection score, LPIPS to the method's own full-step version.

**Decision rules:** if our curve lies above Full HR's across latencies → headline claim at the best operating point.
If ours ≈ ours_fullmask in time → foveation saves little; the speed comes from the two-stage design (re-think the
story). The cheapest ours setting within CI of ours_s14_r14 becomes the new default (expected: 5-step draft).

**Results (2026-11-22, `outputs/experiments/2026-11-22_idea2_pareto/`, 72 prompts; `speed_vs_quality.html`).**
Small-object set (60 prompts); latency = median of 3 repeats on 8 prompts:

| method | focus TOPIQ | focus MUSIQ | PickScore | latency s |
|---|---|---|---|---|
| full_hr_10 | 0.713 | 60.0 | 22.30 | 4.07 |
| full_hr_14 | 0.724 | 61.8 | 22.48 | 5.65 |
| full_hr_20 | 0.729 | 63.7 | 22.66 | 8.03 |
| full_hr_28 | 0.725 | 63.3 | 22.65 | 11.19 |
| full_512_up | 0.439 | 45.6 | 22.74 | 3.23 |
| ours_s14_r14 (old t 0.85) | 0.389 | 41.8 | 22.22 | 3.47 |
| ours_t095_s5_r7 | 0.665 | 56.5 | 22.12 | **1.71** |
| ours_t095_s5_r10 | 0.670 | 57.0 | 22.25 | 2.22 |
| ours_t095_s14_r7 | 0.684 | 61.1 | 22.33 | 2.27 |
| **ours_t095_s14_r10** | **0.685** | 61.3 | 22.44 | **2.78** |
| ours_t095_s14_r14 | 0.687 | 61.3 | 22.52 | 3.47 |
| ours_fullmask_t095 | 0.471 | 48.9 | 22.34 | 6.58 |

Large-subject set (12): Full HR 0.69–0.71 TOPIQ at 4.1–11.2 s; ours t 0.95 0.57–0.60 at 2.6–5.1 s (masks ~2700 tokens).

Paired (small, mean [95% CI]): ours_t095_s14_r10 − full_hr_10: TOPIQ −0.039 [−0.060, −0.016], PickScore +0.13
[−0.03, +0.28]; ours_t095_s14_r14 − full_hr_14: TOPIQ −0.049 [−0.072, −0.026], PickScore +0.03 [−0.14, +0.18].

Supplementary run (`2026-11-22_idea2_pareto_extra`, same 72 prompts): **full_hr_5 2.08 s, TOPIQ 0.645, PickScore
21.07; full_hr_7 2.87 s, TOPIQ 0.684, PickScore 21.83** (small set). Paired at matched speed (small, 60 prompts):
- ours_t095_s14_r7 (2.27 s) − full_hr_7 (2.87 s): TOPIQ −0.001 [−0.027, +0.023], **PickScore +0.50 [+0.30, +0.70]**
- ours_t095_s5_r7 (1.71 s) − full_hr_5 (2.08 s): TOPIQ +0.020 [−0.014, +0.056], **PickScore +1.05 [+0.80, +1.31]**
- ours_t095_s14_r10 (2.78 s) − full_hr_10 (4.07 s): TOPIQ −0.028 [−0.052, −0.004], PickScore +0.14 [−0.04, +0.30]

**Findings:**
1. **Below ~3 s per image, ours dominates Full HR**: at equal or lower latency it has the same focus detail and a
   clearly higher PickScore (Full HR at 5–7 steps degrades globally; ours keeps a 14-step-quality layout from the
   cheap draft). **Above ~4 s Full HR's ceiling is higher** (0.71–0.73 vs our 0.687 max).
2. Full HR barely improves past 10 steps (0.713 → 0.729). Headline speedups for the new default
   (t 0.95, draft 14, refine 7): **2.27 s, 1.26× faster than Full HR 7 with equal detail and better preference;
   1.8× faster than Full HR 10 (−0.03 TOPIQ); 4.9× faster than Full HR 28.**
   Large subjects: Full HR 7 (2.86 s, 0.666) beats ours (3.9 s, 0.596); foveation is for small/medium subjects.
3. The old default (t 0.85) adds almost no detail: 0.39 TOPIQ. **New default: t_switch 0.95, draft 14, refine 7–10**,
   with a drift caveat (see "t_switch: detail vs faithfulness" below).
4. Foveation beats all-full-res inside our pipeline (0.685 vs 0.471, and 2.4× faster): the speed is not only the
   two-stage design.
5. 512² + upscale gets the highest PickScore with the worst detail: PickScore (224 px input) cannot see fine detail,
   so TOPIQ/MUSIQ crops are the detail metric; PickScore checks overall preference only.
6. Large subjects: bigger masks make ours slower and the detail gap larger (−0.1): foveation pays off most for
   small/medium subjects.

### t_switch: detail vs faithfulness (post-hoc analysis, 2026-11-22, no GPU)

**What it is.** Stage 2 VAE-encodes the upsampled draft, re-noises it to `z = (1 − t_switch)·draft + t_switch·noise`
(t = 1 pure noise, t = 0 clean image) and denoises from there. `set_flux2_subtrajectory_timesteps` makes the first
sigma exactly `t_switch`. Higher t_switch erases more of the draft: more room to redraw detail, more freedom to change
objects and layout. Step count is fixed, so the cost is the same at every t_switch.

**Origin of 0.85.** Teammate commit `3d10ad1` (2026-11-09): `scripts/run_benchmark.py` default `--t_switch 0.85`
(function default 0.50), README "re-noise to t = 0.85". `RESULTS.md` reasoning: small objects 0.85 because "at 0.9
and above, the object's content drifts (e.g. the pocket watch turned into a different object)"; large subjects 0.95
because 0.85 added no detail. Their ablation: 0.85 vs 0.95 on 4 prompts. A deliberate faithfulness choice, not a bug.

**Check of their warning** on `2026-11-22_idea2_pareto` (60 small prompts, refine 14):

| | t 0.85 | t 0.95 | Full HR 14 |
|---|---|---|---|
| focus TOPIQ | 0.389 | **0.687** | 0.724 |
| OWLv2 score on focus box | **0.646** | 0.623 | 0.560 |
| focus CLIP | 30.1 | **30.8** | 30.4 |
| PickScore | 22.22 | **22.52** | 22.48 |

- On average the object stays correct at 0.95 (detection above Full HR; no scene below 0.2 at either setting).
- But OWLv2 drops 0.2–0.3 on 5 scenes (ids 15, 17, 27, 39, 49). **Pocket watch (id 15), checked by eye:** at 0.85
  the scene matches the draft and the corner watch has a clear face (soft); at 0.95 the desk is rearranged (books →
  leather case, a ring by the mug), the corner watch becomes a closed gold locket and a second watch appears on the
  paper. Figures: `docs/report/assets/i2_015_{t085,t095,fullhr14}.jpg`.
- The teammate's warning is partly right: 0.95 trades faithfulness to the draft for detail. Our headline metrics do
  not measure faithfulness.

**To do:** LPIPS draft → output (inside / outside mask) at 0.85 vs 0.95 on the 24 multi-object scenes (drafts saved as
`lr_draft.jpg`; no GPU). Then, on GPU: a t_switch sweep 0.85 / 0.88 / 0.90 / 0.92 / 0.95, and "focus at 0.95,
background tied to the draft" (re-inject the noised draft outside the mask during early refine steps).

## Idea 3A. 2K detail at ~1K cost

**Question:** instead of "same image faster", "better image at the same cost": a 2048² image whose focus objects have
true 2K detail and whose periphery is 1024² (native quality), for about the cost of one standard 1K image.

**Data:** 12 small + 6 large + 6 near/far multi-object scenes. **Script:** [scripts/run_hires2k.py](scripts/run_hires2k.py).

**Methods:** full_hr_2k_28 (reference, ~5× our cost), full_hr_2k_14 (first 10 scenes), full_hr_1k_bicubic,
full_hr_1k_sr (Real-ESRGAN x2: the obvious competitor), ours_2k (512² draft → mask → Stage 2 on 128×128 tokens).

**Gate (first, ~5 min):** 2 scenes, full_hr_2k_28 + ours_2k. We look at them together; if the model or the LoRA is bad
at 2K, stop here.

**Gate result (2026-11-22, `outputs/experiments/2026-11-22_idea3a_hires2k_gate/`):**
- id 0 (fox, small, t 0.85): full 2K 59.1 s vs ours 9.3 s (6.4×, HR area 2.5%). Scene fine, but the fox is blocky
  (stair-step edges): the 512² draft upsampled 4× is not repaired at t 0.85 (same failure as Idea 1).
- id 100 (old fisherman, large, t 0.95): full 2K 59.3 s vs ours 20.1 s (2.95×, HR area 55%). Sharp, detailed face,
  comparable to full 2K.
- Verdict: **2K works at t 0.95** → full run uses 0.95 for every set.

**Full-run results (2026-11-22, `outputs/experiments/2026-11-22_idea3a_hires2k/`, 24 scenes, t_switch 0.95):**

| method | focus TOPIQ | focus MUSIQ | periphery TOPIQ | PickScore | latency s |
|---|---|---|---|---|---|
| full_hr_2k_28 | 0.541 | 59.3 | 0.400 | 22.37 | 59.4 |
| full_hr_2k_14 (10 scenes) | 0.655 | 65.8 | 0.409 | 21.65 | 30.0 |
| full_hr_1k_bicubic | 0.381 | 51.2 | 0.332 | 22.68 | 11.2 |
| **full_hr_1k_sr** (Real-ESRGAN ×2) | **0.556** | 64.2 | **0.446** | 22.62 | 11.6 |
| ours_2k | 0.388 | 50.4 | 0.329 | 22.26 | 13.3 |

Paired TOPIQ (ours_2k − X): vs 1k_sr −0.168 [−0.207, −0.129]; vs full 2K −0.153 [−0.212, −0.092];
vs 1k_bicubic +0.007 [−0.023, 0.039]. Mean HR area 23%.

**Verdict: 3A fails in its current form.** Ours at 2K is no better than a bicubic-upscaled 1K image, clearly worse
than 1K + Real-ESRGAN, and slower than both. Visually: plausible scenes, soft subjects (e.g. id 3 cat lacks fur detail;
the gate's fisherman looked sharp but scores 0.36). Likely causes: the full-res region starts from a 512² draft
upsampled 4×, and the foveated LoRA was trained at 1K. Possible fixes (not run): 1024² draft for 2K targets, or a
1K → 2K cascade (generate 1K with ours, then foveated 2K refinement of the focus only). **Takeaway for the paper:
claim the 1K speed/quality result; 1K + super-resolution is the strong baseline any high-res claim must beat.**

**Metrics:** focus-crop IQA at native 2K scale, periphery IQA on corners away from the object, PickScore, latency.

**Decision rules:** ours_2k focus quality ≥ full_hr_1k_sr and close to full_hr_2k_28 at ≤ ~1.2× the cost of full_hr_1k →
strong result. Periphery must not be worse than full_hr_1k_bicubic.

**Results:** _(pending)_

## Idea 3B. Single pass "look, then focus"

**Question:** generate once instead of twice: glance at the whole scene at low resolution, find the objects mid-generation,
switch only those regions to full resolution, finish. Periphery is never regenerated; no CLIPSeg needed in the
attention variant.

**Honest expectation (review, 2026-11-20):** not a big speed win. Compute is dominated by the refine stage; a 5-step
draft (Idea 2) already saves ~17%. The value to test is quality and coherence (one trajectory), model-intrinsic
localization, and the base for multiple fixations (one per object, at different times).

**Data:** 30 small-object + 24 multi-object scenes. **Script:** [scripts/run_single_pass.py](scripts/run_single_pass.py),
method `SemanticFoveatedPipeline.run_single_pass`.

**Methods:** full_hr_14, ts_14_14 (current), ts_5_14, sp_{0.95,0.90,0.85}_14 (switch at that noise level),
sp_0.90_10, sp_attn_0.90_14 (attention mask).

**Decision rules:** a single-pass setting must match ts_14_14 quality (within CI) at ≤ ts_5_14 latency, or beat it in
quality at equal latency; otherwise stop 3B. If the attention mask matches CLIPSeg coverage, CLIPSeg can be removed.

**Results (2026-11-22, `outputs/experiments/2026-11-22_idea3b_single_pass/`, 54 scenes; OOM-killed at 39 and resumed):**

| method | TOPIQ | MUSIQ | PickScore | latency s |
|---|---|---|---|---|
| full_hr_14 | 0.675 | 58.2 | 22.11 | 5.63 |
| ts_14_14 (t 0.85) | 0.327 | 36.7 | 21.69 | 3.94 |
| ts_5_14 (t 0.85) | 0.295 | 30.5 | 21.22 | 3.34 |
| **ts_14_14_t095** | **0.611** | 57.2 | 21.93 | 3.94 |
| **ts_5_14_t095** | 0.586 | 52.5 | 21.90 | **3.34** |
| sp_0.95_14 | 0.580 | 51.7 | 21.97 | 3.54 |
| sp_0.90_14 | 0.504 | 47.8 | 21.72 | 3.67 |
| sp_0.85_14 | 0.495 | 48.0 | 21.81 | 3.94 |
| sp_0.90_10 | 0.501 | 47.0 | 21.70 | 2.90 |
| sp_attn_0.90_14 | 0.485 | 45.8 | 21.53 | 3.97 |

Paired differences (TOPIQ, mean [95% CI]): sp_0.95_14 − ts_5_14_t095 = −0.006 [−0.043, 0.029];
sp_0.95_14 − ts_14_14_t095 = −0.032 [−0.067, 0.003].

**Findings:**
1. **Decision rule fails → stop 3B.** The best single pass (switch at 0.95) equals the 5-step-draft two-stage in
   quality but is slower (3.54 vs 3.34 s). Switching later (0.90 / 0.85) loses detail; the attention mask is worse here
   and slower (probe reads all 25 layers).
2. Confirms the t_switch finding on 54 more scenes: 0.85 → 0.95 doubles focus detail (0.33 → 0.61) at equal cost.
3. **New default candidate: two-stage, 5-step draft, t 0.95**: 3.34 s (1.7× faster than Full HR 14, 3.3× than
   Full HR 28) with TOPIQ 0.586 vs 0.675; 14-step draft gives 0.611 at 3.94 s. A detail gap to Full HR 14 remains on
   these single-object + multi scenes (small set 0.67 vs 0.73); Idea 2 maps the full curve.

---

## Review notes (2026-11-20, before session 1)

Problems found in the plan and how they were fixed:
1. Single-pass speed was over-claimed (30%); real gain over a 5-step draft is ~0 → 3B re-scoped to quality/localization; 3A added.
2. Coverage was circular (CLIPSeg region vs CLIPSeg mask) → OWLv2 boxes on the full-mask output.
3. CLIPSeg crops favoured ours → OWLv2 crops.
4. Per-object merge could win by using more tokens → equal-budget control `ours_max_matched`.
5. Wrong retraining control → `bbox` / `saliency` LoRAs (trained on multi-region masks).
6. Near large objects may need t_switch 0.95 → `ours_pp_t095`.
7. Counting kids measures the draft, not foveation → dropped count metric.
8. Some focus phrases differ from the prompt wording → content-word matching for attention (2 manual aliases).
9. Primary metrics fixed before running (Idea 2) to avoid cherry-picking.

## Next after session 1

- t_switch faithfulness: draft → output LPIPS (no GPU), then the t_switch sweep and the "focus at 0.95, background
  tied to the draft" variant (see Idea 2, "t_switch: detail vs faithfulness").

- Multi-object step 2: instance masks (one blob per detected instance), dilation scaled to object size.
- Multi-object step 3: per-region strength (small/far objects refined more).
- Multi-object step 4: per-region prompts. Step 6: token budget allocation with priorities.
- RALU comparison (closest published spatial acceleration) once the headline setting is chosen.
- Retrain a multi-blob LoRA only if Idea 1 says the LoRA is the bottleneck.
