"""Idea 2: honest baselines as speed-vs-quality curves (60 small-object + 12 large-subject prompts).

Methods:
  full_hr_{10,14,20,28}   standard 1024^2 at several step counts (the baseline curve)
  full_512_up             512^2 generation (28 steps) upscaled 2x bicubic ("why not just generate small?")
  ours_t095_s{5,14}_r{7,10,14}  ours with draft steps s, refine steps r, t_switch 0.95
  ours_s14_r14, ours_s5_r10     ours at the old default t_switch (0.85 small / 0.95 large)
  ours_fullmask_t095            draft 14 + refine 14, every token full-res (isolates what foveation saves)

Primary quality metrics (fixed before running, see EXPERIMENTS.md): focus-crop TOPIQ-NR and whole-image
PickScore. Secondary: MUSIQ, CLIP-IQA, focus CLIP, OWLv2 detection score, LPIPS to the same method's
full-step version (convergence). Every crop uses the OWLv2 box found in that image itself.

Latency: every run is timed; the first --timing_n prompts are repeated --timing_repeats times and the median
is stored in latency_med_s (used for the curves).

    python scripts/run_pareto.py --device cuda:0 [--smoke]
    python scripts/make_curves.py outputs/experiments/<date>_idea2_pareto
"""

import argparse
import os
import sys
import time

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.semantic_foveation.benchmark import BENCHMARK_PROMPTS, LARGE_SUBJECT_PROMPTS
from src.semantic_foveation.exp_common import (SceneBudget, add_common_args, crop_of, jdump, load_pipeline, make_suite,
                                               reference_boxes, select_scenes, sheet, steps, warmup)
from src.semantic_foveation.expkit import Experiment, table_with_ci

H = 1024
FULL = [5, 7, 10, 14, 20, 28]
# (draft steps, refine steps, t_switch); t_switch None = the set's default (0.85 small / 0.95 large, teammate setting).
# Idea 1 (2026-11-22) showed t_switch 0.85 adds almost no detail, so the curve is swept at 0.95 and 0.85 is kept as
# the old-default reference.
OURS = [(14, 14, None), (5, 10, None),
        (5, 7, 0.95), (5, 10, 0.95), (5, 14, 0.95), (14, 7, 0.95), (14, 10, 0.95), (14, 14, 0.95)]


def ours_name(s, r, t):
    return f"ours_s{s}_r{r}" if t is None else f"ours_t{round(t * 100):03d}_s{s}_r{r}"


METHODS = [f"full_hr_{n}" for n in FULL] + ["full_512_up"] + [ours_name(*o) for o in OURS] + ["ours_fullmask_t095"]
SPEC = {ours_name(*o): o for o in OURS}
SPEC["ours_fullmask_t095"] = (14, 14, 0.95)
REFERENCE = {**{f"full_hr_{n}": "full_hr_28" for n in FULL},
             **{ours_name(*o): ("ours_s14_r14" if o[2] is None else "ours_t095_s14_r14") for o in OURS},
             "ours_fullmask_t095": "ours_t095_s14_r14"}


def scene_list():
    return ([dict(s, set="small", t_switch=0.85) for s in BENCHMARK_PROMPTS] +
            [dict(s, set="large", t_switch=0.95) for s in LARGE_SUBJECT_PROMPTS])


def main():
    parser = add_common_args(argparse.ArgumentParser())
    parser.add_argument("--timing_n", type=int, default=8)
    parser.add_argument("--timing_repeats", type=int, default=3)
    parser.add_argument("--only", nargs="*", default=None, help="run only these methods (e.g. a supplementary run)")
    parser.add_argument("--tag", type=str, default="", help="suffix for the experiment folder name")
    args = parser.parse_args()
    global METHODS
    if args.only:
        METHODS = [m for m in METHODS if m in set(args.only)]
    scenes = select_scenes(scene_list(), args)
    exp = Experiment("idea2_pareto" + (f"_{args.tag}" if args.tag else "") + ("_smoke" if args.smoke else ""), args, METHODS, root=args.exp_root)
    pipe = load_pipeline(args)
    suite = make_suite(args)
    warmup(pipe, scenes[0]["prompt"], [scenes[0]["focus_prompt"]])
    mk_kw = dict(selection_mode="threshold", threshold=args.mask_threshold, dilation_blocks=args.dilation_blocks,
                 target_height=H, target_width=H)

    def generate(item, cached, method):
        """Returns (image, latency, info dict)."""
        prompt, seed, focus = item["prompt"], item["seed"], item["focus_prompt"]
        if method.startswith("full_hr_"):
            img, t = pipe.run_single_stage_full_hr(prompt, seed=seed, num_steps=steps(args, int(method.split("_")[-1])),
                                                   cached_prompts=cached)
            return img, t, {"stage2_tokens": 4096}
        if method == "full_512_up":
            img, t = pipe.run_single_stage_full_hr(prompt, seed=seed, num_steps=steps(args, 28), cached_prompts=cached,
                                                   target_height=512, target_width=512)
            t0 = time.perf_counter()
            img = img.resize((H, H), Image.Resampling.BICUBIC)
            return img, t + time.perf_counter() - t0, {"stage2_tokens": 1024}
        s, r, t = SPEC[method]
        t = item["t_switch"] if t is None else t
        full = method.startswith("ours_fullmask")
        d = pipe.run_stage1_draft(prompt, seed=seed, draft_factor=4, stage1_steps=steps(args, s), cached_prompts=cached)
        mk = pipe.localizer.infer_mask(d.draft_image_low, focus, **mk_kw)
        img, t2 = pipe.run_stage2_refinement(prompt, d, None if full else mk.mask_token_grid, None if full else mk.mask_full_res,
                                             seed=seed, stage2_steps=steps(args, r), t_switch=t,
                                             lora_mode="random", cached_prompts=cached)
        mask_t = 0.0 if full else mk.inference_time_s
        return img, d.stage1_time_s + mask_t + t2, {"stage1_s": d.stage1_time_s, "mask_s": mask_t, "stage2_s": t2,
                                                     "stage2_tokens": 4096 if full else mk.num_tokens,
                                                     "hr_area": 1.0 if full else mk.hr_block_ratio, "t_switch": t}

    budget = SceneBudget(args)
    for n, item in enumerate(scenes):
        pid = item["id"]
        if exp.is_done(pid):
            continue
        if budget.exhausted():
            break
        t_scene = time.time()
        cached = pipe.encode_prompt_cached(item["prompt"])
        R = {}
        for method in METHODS:
            img, t, info = generate(item, cached, method)
            lat = [t]
            if n < args.timing_n and not args.smoke:
                for _ in range(args.timing_repeats - 1):
                    lat.append(generate(item, cached, method)[1])
            R[method] = dict(image=img, latency=t, latency_med=float(np.median(lat)), info=info)

        rows = []
        for method, r in R.items():
            own = reference_boxes(suite, r["image"], [item["focus_prompt"]])[0]
            box = crop_of(own, H)
            ref = REFERENCE.get(method)
            if ref and ref != method and ref in R:
                lp = suite.lpips(r["image"], R[ref]["image"])
            else:
                lp = 0.0 if ref == method else float("nan")
            rows.append({"id": pid, "set": item["set"], "category": item["category"], "method": method,
                         "latency_s": r["latency"], "latency_med_s": r["latency_med"], "timed_repeats": n < args.timing_n,
                         "det_score": own["score"], "crop_box": jdump(box), "lpips_to_ref": lp, **r["info"],
                         **suite.image_metrics(r["image"], item["prompt"]),
                         **suite.object_metrics(r["image"], item["focus_prompt"], box)})
            exp.save_image(pid, method, r["image"], png=not args.no_png)
        show = ["full_hr_28", "full_hr_14", "full_hr_10", "full_512_up", "ours_s14_r14", "ours_t095_s14_r14", "ours_t095_s5_r10"]
        show = [m for m in show if m in R] or list(R)
        sheet([("image", [(m, R[m]["image"]) for m in show]),
               ("focus", [(m, R[m]["image"].crop(crop_of(reference_boxes(suite, R[m]["image"], [item["focus_prompt"]])[0], H))) for m in show])],
              os.path.join(exp.scene_dir(pid), "sheet.jpg"))
        exp.add_rows(rows)
        exp.finish_scene(pid, len(scenes))
        budget.tick()
        exp.log(f"[{n + 1}/{len(scenes)}] id={pid} " + " ".join(f"{m}={R[m]['latency']:.2f}" for m in METHODS) +
                f" | scene {time.time() - t_scene:.0f}s")

    df = exp.dataframe()
    q = [c for c in ["focus_topiq_nr", "pickscore", "focus_musiq", "focus_clip_iqa", "focus_clip", "det_score",
                     "lpips_to_ref", "latency_s"] if c in df.columns]
    exp.write_summary("# Idea 2: speed vs quality\n\nPrimary metrics: focus_topiq_nr, pickscore.\n\n" +
                      table_with_ci(df, ["method"], q, order=METHODS) +
                      "\n## By set\n\n" + table_with_ci(df, ["method", "set"], q[:2] + ["latency_s"], order=METHODS) +
                      "\nCurves: run scripts/make_curves.py on this folder (speed_vs_quality.html).\n")


if __name__ == "__main__":
    main()
