# Semantic Foveated Diffusion

A two-stage, text-guided mixed-resolution **image generation** pipeline built on [Foveated Diffusion](https://arxiv.org/abs/2603.23491) ([`bchao1/foveated_diffusion`](https://github.com/bchao1/foveated_diffusion)).

Standard Foveated Diffusion needs a pre-specified resolution mask (a fixed circle or a gaze point). **Semantic Foveated Diffusion** infers *where* to spend high-resolution tokens from a cheap low-resolution draft and a text description of what matters.

![Semantic Foveated Diffusion Pipeline](assets/method_pipeline.png)

## Method

**Inputs:** a scene prompt (*"a wide snowy mountain landscape, a skier in a red jacket…"*) and a focus prompt (*"a skier in a red jacket"*).

1. **Stage 1 (draft):** generate a 256² draft (16×16 = 256 tokens, 14 steps) with FLUX.2-klein-base-4B.
2. **Mask:** run CLIPSeg (`CIDAS/clipseg-rd64-refined`) on the draft and focus prompt. Threshold the heatmap at 0.5 and dilate by 2 blocks to get a block-aligned mask on the 32×32 token grid.
3. **Stage 2 (foveated refinement):**
   - VAE-encode the upsampled draft. Keep full-resolution tokens inside the mask and ½-resolution tokens outside: $L = m + (4096 - m)/4$ tokens.
   - Re-noise to $t = 0.85$ and denoise in 14 steps with Foveated Diffusion's CRPA attention and pretrained `fov_random` LoRA. ($t = 0.95$ adds much more detail at the same cost; see [Experiments](#experiments-session-1-2026-11-22) below. The scripts still default to 0.85.)
   - Decode both resolutions and blend with a smoothed mask.

## Results

The method is 3.4× faster than full 1024² generation end to end for small subjects (3.7 s vs 12.6 s on an RTX 5090), and about 2.3× faster for large foreground subjects on plain backgrounds. The focus object is much sharper than the low-res draft, but full-resolution generation is still more detailed. See [**RESULTS.md**](RESULTS.md).

## Experiments (session 1, 2026-11-22)

Four experiments that worked, plus ablations and negative results worth reporting. All on one RTX 5090, 1024² output, text encoding excluded from latency. Full details, figures and confidence intervals: [**REPORT.md**](REPORT.md); run log and decisions: [**EXPERIMENTS.md**](EXPERIMENTS.md); visual report: [docs/report/index.html](docs/report/index.html); presenter notes for the slides: [docs/slides_guide/index.html](docs/slides_guide/index.html).

**Metrics.** Focus quality is TOPIQ / MUSIQ (no-reference image quality) on a crop around the object. Whole-image quality is PickScore (a human-preference model). Object boxes come from **OWLv2**, a detector used only for evaluation, never for building masks. An object is **missed** if less than half of its box is at full resolution.

### What worked

**1. Re-noise level (`t_switch`) 0.85 → 0.95: detail at no extra cost.** Stage 2 starts from $z = (1-t)\cdot\text{draft} + t\cdot\text{noise}$. At 0.85 (the original choice, made to keep objects faithful to the draft) the refinement adds almost no detail. 60 small-object prompts, 14-step draft + 14 refine steps, 3.5 s:

| | focus TOPIQ | focus MUSIQ | PickScore |
|---|---|---|---|
| ours, t 0.85 | 0.389 | 42 | 22.22 |
| ours, t 0.95 | 0.687 | 61 | 22.52 |
| Full res, 14 steps (5.7 s) | 0.724 | 62 | 22.48 |

*Trade-off, not a free win:* at 0.95 the image drifts further from the draft; the OWLv2 score dropped on 5 of 60 prompts (ids 15, 17, 27, 39, 49), and the pocket watch (id 15) became a closed locket.

**2. Speed vs quality against fair baselines.** Full resolution given fewer steps to match our time. Below ~3 s per image ours wins: ours (t 0.95, draft 14, refine 7) at 2.27 s matches Full res 7 steps (2.87 s) on focus TOPIQ (0.684 both) with a higher PickScore (+0.50 [0.30, 0.70]). Above ~4 s Full res has the higher ceiling (10 steps: 0.713 vs our best 0.687). Close-ups (subject ≈ 40% of the image) gain nothing. Foveation is for small objects under a tight time budget.

**3. Several objects: one full-res region per object.** Real prompts name several things. With one focus region 69% of far objects get no full-res tokens. Our first multi-object version merged all objects' CLIPSeg heatmaps and thresholded once; a large near object dominates and small far ones fall below the threshold (29% missed). Normalising and thresholding **each object on its own**, then taking the union (`merge_mode="per_prompt"`), gives every named object a region. Same published LoRA, no retraining. 24 scenes, 54 objects (42 far):

| | far missed | far MUSIQ | time |
|---|---|---|---|
| Full res, 28 steps | – | 51 | 11.2 s |
| Full res, 14 steps | – | 52 | 5.6 s |
| one focus region | 69% | 47 | 4.1 s |
| all objects, shared threshold | 29% | 53 | 4.1 s |
| shared threshold, same token count as ours | 10% | 53 | 4.5 s |
| **ours, threshold per object** | **7%** | **54** | **4.5 s** |
| ours, attention mask (512² draft) | 5% | 53 | 5.4 s |

Far objects reach full-resolution detail 2.5× faster than 28-step full res (only ~1.2× vs 14 steps, because 31–41% of the image is full-res with 2–3 objects). Most of the gain comes from giving every object tokens: the equal-token control misses 10%. Near objects stay slightly below full res (MUSIQ 62 vs 65–67). Missed % is measured on the t 0.85 run, whose layout stays closest to the draft the mask was made from.

**4. The generator's own attention as the localizer.** Instead of CLIPSeg, a read-only probe ([attn_probe.py](src/semantic_foveation/attn_probe.py)) records how much each image patch attends to each object's words, over all 25 DiT layers and 14 draft steps, and thresholds that heatmap like CLIPSeg's. Same 512² draft, same OWLv2 boxes:

| | heatmap peak in the object's box | only this one finds it | far missed (final image) | near missed | extra time |
|---|---|---|---|---|---|
| attention | **87%** | 10 | **5%** | **8%** | 0.44 s |
| CLIPSeg | 70% | 1 | 7% | 17% | 0.02 s |

Sign test on the 11 disagreements: p = 0.012 (second run with t 0.95 boxes: 72% vs 48%, 14 to 1, p = 0.001). Far-object detail is equal (TOPIQ 0.645 both). Reading attention as a localization map is known (Prompt-to-Prompt, DAAM, ConceptAttention); the new part is using it in the loop to place the foveation mask. Today the probe costs 0.44 s (5.36 s vs 5.06 s for CLIPSeg on the same draft); reading 2–3 layers should make it nearly free.

### Ablations for the paper (including what did not work)

| ablation | result | status |
|---|---|---|
| t_switch 0.85 → 0.95 | focus detail ×1.8 at equal cost; layout drifts, object changes on ~5/60 | **keep** (largest effect found) |
| refine 14 → 7 steps | −1.2 s, no measurable detail loss | **keep** |
| draft 14 → 5 steps | −0.6 s, −0.02 TOPIQ | optional |
| single focus → every object | far missed 69% → 7%; far TOPIQ 0.531 → 0.602 | **keep** |
| shared threshold → per-object threshold | misses 29% → 7%, but equal-token shared threshold reaches 10% | keep; claim "every object needs tokens", not the rule itself |
| `fov_random` vs `fov_bbox` vs `fov_saliency` LoRA | no difference on multi-region masks | no retraining needed |
| 256² → 512² draft | far TOPIQ 0.602 → 0.645, +0.5 s | optional |
| CLIPSeg → model's attention | pointing 70% → 87% on the same draft, p = 0.012; +0.44 s | promising; needs a cheaper probe |
| foveated → all tokens full-res in Stage 2 | all full-res is *worse* (TOPIQ 0.47 vs 0.69) and 2.4× slower | open question; explain before claiming |
| **2K output at 1K cost** | ours at 2K ≈ bicubic-upscaled 1K (focus TOPIQ 0.388 vs 0.381); 1K + Real-ESRGAN is better (0.556) and faster | **did not work** |
| **single pass "look, then focus"** (switch regions to full res mid-generation) | same quality as two-stage with a 5-step draft (−0.006 TOPIQ), but slower (3.54 s vs 3.34 s) | **did not work** |
| **shorter text padding** (512 → 128 / real length) | 1.1–1.25× faster but changes the image (objects shrink; 13–16 dB PSNR vs ≥ 25 dB for reruns) | **dropped** |

**Limitations.** No-reference metrics and no human study yet; one seed per prompt; drift from the draft at t 0.95 is not yet measured (LPIPS); latency on one GPU type, batch 1, no compilation.

**Next.** Pick 2–3 attention layers/steps offline from the saved probe maps and make attention the default localizer; measure draft→output drift at t 0.85 / 0.90 / 0.95; more seeds for the multi-object set; a blind human A/B test; compare with RALU.

## Repository structure

```text
├── src/
│   ├── diffsynth_fov/            # Foveated FLUX.2 DiT (CRPA attention) & pipeline (from upstream)
│   ├── masks/                    # Geometric mask primitives (from upstream)
│   └── semantic_foveation/
│       ├── pipeline.py           # Stage 1 draft, Stage 2 foveated refinement, full-HR baseline
│       ├── localizer.py          # CLIPSeg heatmap -> block-aligned foveation mask (incl. per-object merge)
│       ├── attn_probe.py         # DiT text-to-image attention as the localizer
│       ├── benchmark.py          # Small-object (60), large-subject (12) and multi-object (24) prompt sets
│       ├── metrics.py            # Focus-crop CLIP-IQA, HF energy, CLIP score
│       ├── eval_plus.py          # TOPIQ, MUSIQ, PickScore, OWLv2 boxes, LPIPS
│       └── exp_common.py, expkit.py  # Shared experiment runner (resumable, per-scene saving, viewer)
├── scripts/
│   ├── infer_semantic_foveation.py   # Single-prompt inference
│   ├── run_benchmark.py              # Quality benchmark (all methods, 60 prompts)
│   ├── run_timing.py                 # Repeated latency measurement
│   ├── ablation_negative_prompt.py   # Negative prompt x t_switch ablation
│   ├── generate_results_figures.py   # Qualitative figure
│   ├── generate_method_figure.py     # Method diagram
│   ├── run_multi_object.py           # Several objects per scene, mask merge rules, attention localizer
│   ├── run_pareto.py                 # Speed vs quality against Full HR at several step counts
│   ├── run_hires2k.py                # 2K at 1K cost (negative)
│   ├── run_single_pass.py            # Single pass "look, then focus" (negative)
│   ├── compare_text_padding.py       # Shorter text padding (dropped)
│   ├── session.sh, vast_setup.sh, pull_results.sh, prefetch_models.py  # GPU session tooling
│   └── make_report_assets.py, make_viewer.py, make_curves.py, make_videos.py  # Report figures
├── data/                             # small_object_benchmark_60.csv, large_subject_12.csv, multi_object_24.csv
├── results/                          # per-prompt metrics and timing CSVs
├── docs/report/                      # Visual report (index.html) and figures
├── docs/slides_guide/                # Presenter guide for the result slides
├── tests/fake_pipe.py                # Fake generator for CPU dry runs (SFD_FAKE_PIPE=1)
├── RESULTS.md, REPORT.md, EXPERIMENTS.md
```

## Quick start

```bash
python scripts/infer_semantic_foveation.py \
  --prompt "A wide snowy mountain landscape, a skier in a red jacket descending the slope in the distance" \
  --focus_prompt "a skier in a red jacket" \
  --output_dir outputs/demo_skier

python scripts/run_benchmark.py --device cuda:0
python scripts/run_benchmark.py --prompt_set large --t_switch 0.95 --device cuda:0
python scripts/run_timing.py --device cuda:0
python scripts/generate_results_figures.py --ids 31 15 47
python scripts/generate_results_figures.py --metrics_csv results/large_subject_metrics.csv \
  --ids 101 103 100 --crop_side 320 --out assets/large_subject_comparison.png

# session-1 experiments (see REPORT.md section 15 for the full GPU workflow)
python scripts/run_multi_object.py --t_switch 0.85
python scripts/run_pareto.py
bash scripts/session.sh idea1 idea1_t095 idea2   # chunked, resumable runs on a GPU box
```
