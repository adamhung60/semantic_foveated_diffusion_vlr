"""Idea 3B: "look, then focus" -- one trajectory, no separate draft (SemanticFoveatedPipeline.run_single_pass).

Methods:
  full_hr_14        standard 1024^2, 14 steps (reference cost)
  ts_14_14          current two-stage method (256^2 draft 14 steps + refine 14 steps)
  ts_5_14           two-stage with a 5-step draft (the cheap competitor found in the review)
  sp_<s>_<n>        single pass: 512^2 glance until sigma = s, promote the mask, n mixed-res steps to the end
  sp_attn_0.90_14   single pass whose mask comes from the DiT's own attention during the glance (no CLIPSeg)

Each object is evaluated on a crop around its OWLv2 box in that method's own image (layouts differ between
the 256^2-draft and 512^2-glance families). See EXPERIMENTS.md (Idea 3B).

    python scripts/run_single_pass.py --device cuda:0 [--smoke]
"""

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.semantic_foveation.attn_probe import AttentionProbe, phrase_token_groups, probe_heatmaps
from src.semantic_foveation.benchmark import BENCHMARK_PROMPTS, MULTI_OBJECT_PROMPTS
from src.semantic_foveation.exp_common import (SceneBudget, add_common_args, crop_of, draw_boxes, jdump, load_pipeline, make_suite,
                                               overlay_mask, reference_boxes, select_scenes, sheet, steps, warmup)
from src.semantic_foveation.expkit import Experiment, table_with_ci

H = 1024
SP = [(0.95, 14), (0.90, 14), (0.85, 14), (0.90, 10)]
METHODS = ["full_hr_14", "ts_14_14", "ts_5_14", "ts_14_14_t095", "ts_5_14_t095"] + [f"sp_{s:.2f}_{n}" for s, n in SP] + ["sp_attn_0.90_14"]


def scene_list():
    out = [dict(s, phrases=[s["focus_prompt"]], set="small") for s in BENCHMARK_PROMPTS[:30]]
    out += [dict(s, phrases=s["focus_prompts"], set="multi") for s in MULTI_OBJECT_PROMPTS]
    return out


def main():
    parser = add_common_args(argparse.ArgumentParser())
    parser.add_argument("--t_switch", type=float, default=0.85)
    args = parser.parse_args()
    scenes = select_scenes(scene_list(), args)
    exp = Experiment("idea3b_single_pass" + ("_smoke" if args.smoke else ""), args, METHODS, root=args.exp_root)
    pipe = load_pipeline(args)
    suite = make_suite(args)
    warmup(pipe, scenes[0]["prompt"], scenes[0]["phrases"])
    mk_kw = dict(selection_mode="threshold", threshold=args.mask_threshold, dilation_blocks=args.dilation_blocks,
                 merge_mode="per_prompt", target_height=H, target_width=H)

    budget = SceneBudget(args)
    for n, item in enumerate(scenes):
        pid, prompt, seed, phrases = item["id"], item["prompt"], item["seed"], item["phrases"]
        if exp.is_done(pid):
            continue
        if budget.exhausted():
            break
        t_scene = time.time()
        cached = pipe.encode_prompt_cached(prompt)
        R = {}
        img, t = pipe.run_single_stage_full_hr(prompt, seed=seed, num_steps=steps(args, 14), cached_prompts=cached)
        R["full_hr_14"] = dict(image=img, latency=t, tokens=4096, mask=None, extra={})

        for name, s1, ts in (("ts_14_14", 14, args.t_switch), ("ts_5_14", 5, args.t_switch),
                             ("ts_14_14_t095", 14, 0.95), ("ts_5_14_t095", 5, 0.95)):
            d = pipe.run_stage1_draft(prompt, seed=seed, draft_factor=4, stage1_steps=steps(args, s1), cached_prompts=cached)
            mk = pipe.localizer.infer_mask(d.draft_image_low, phrases, **mk_kw)
            img, t2 = pipe.run_stage2_refinement(prompt, d, mk.mask_token_grid, mk.mask_full_res, seed=seed,
                                                 stage2_steps=steps(args, 14), t_switch=ts,
                                                 lora_mode="random", cached_prompts=cached)
            R[name] = dict(image=img, latency=d.stage1_time_s + mk.inference_time_s + t2, tokens=mk.num_tokens,
                           mask=mk.mask_low.cpu().numpy() > 0.5, extra={"stage1_s": d.stage1_time_s, "stage2_s": t2,
                                                                         "hr_area": mk.hr_block_ratio}, preview=d.draft_image_upsampled)

        def clipseg_mask(preview, _maps):
            return pipe.localizer.infer_mask(preview, phrases, **mk_kw)

        def attn_mask(_preview, maps):
            return pipe.localizer.mask_from_heatmaps(probe_heatmaps(maps), target_height=H, target_width=H,
                                                     threshold=args.mask_threshold, dilation_blocks=args.dilation_blocks)

        runs = [(f"sp_{s:.2f}_{n_post}", s, n_post, clipseg_mask, None) for s, n_post in SP]
        groups = phrase_token_groups(pipe.pipe.tokenizer, prompt, phrases)
        runs.append(("sp_attn_0.90_14", 0.90, 14, attn_mask, AttentionProbe(pipe.pipe.dit, groups, grid_hw=(32, 32))))
        for name, s, n_post, fn, probe in runs:
            out = pipe.run_single_pass(prompt, phrases, seed=seed, glance_steps=steps(args, 14), switch_sigma=s,
                                       post_steps=steps(args, n_post), cached_prompts=cached, mask_fn=fn, probe=probe)
            if probe is not None:
                probe.remove()
            tm = out["times"]
            R[name] = dict(image=out["image"], latency=tm["total"], tokens=out["mask"].num_tokens,
                           mask=out["mask"].mask_low.cpu().numpy() > 0.5, preview=out["preview"].resize((H, H)),
                           extra={"glance_s": tm["glance"], "mask_s": tm["mask"], "promote_s": tm["promote"],
                                  "post_s": tm["post"], "glance_steps_run": out["glance_steps_run"],
                                  "hr_area": out["mask"].hr_block_ratio})

        rows = []
        for method, r in R.items():
            own = reference_boxes(suite, r["image"], phrases)
            im = suite.image_metrics(r["image"], prompt)
            for k, phrase in enumerate(phrases):
                box = crop_of(own[k], H)
                rows.append({"id": pid, "set": item["set"], "method": method, "focus_idx": k, "focus": phrase,
                             "scale": item.get("focus_scales", ["single"] * len(phrases))[k],
                             "latency_s": r["latency"], "stage2_tokens": r["tokens"], "det_score": own[k]["score"],
                             "crop_box": jdump(box), **r["extra"], **im, **suite.object_metrics(r["image"], phrase, box)})
            exp.save_image(pid, method, r["image"], png=not args.no_png)
            if r["mask"] is not None:
                exp.save_mask(pid, method, r["mask"])
            if r.get("preview") is not None:
                exp.save_image(pid, f"{method}__preview", r["preview"], png=False)

        show = ["full_hr_14", "ts_14_14", "ts_5_14", "sp_0.90_14", "sp_0.90_10", "sp_attn_0.90_14"]
        srows = [("image", [(m, R[m]["image"]) for m in show]),
                 ("preview + mask", [(m, overlay_mask(R[m]["preview"], R[m]["mask"])) if R[m].get("preview") is not None else (m, R[m]["image"]) for m in show])]
        for k, phrase in enumerate(phrases):
            srows.append((phrase, [(m, R[m]["image"].crop(crop_of(reference_boxes(suite, R[m]["image"], [phrase])[0], H))) for m in show]))
        sheet(srows, os.path.join(exp.scene_dir(pid), "sheet.jpg"))
        exp.add_rows(rows)
        exp.finish_scene(pid, len(scenes))
        budget.tick()
        exp.log(f"[{n + 1}/{len(scenes)}] id={pid} " + " ".join(f"{m}={R[m]['latency']:.2f}s" for m in METHODS) +
                f" | glance steps run={R['sp_0.90_14']['extra']['glance_steps_run']} | scene {time.time() - t_scene:.0f}s")

    df = exp.dataframe()
    q = [c for c in ["focus_topiq_nr", "focus_musiq", "focus_clip_iqa", "focus_hf", "focus_clip", "det_score", "pickscore"] if c in df.columns]
    per_scene = df.drop_duplicates(["id", "method"])
    t_cols = [c for c in ["latency_s", "glance_s", "mask_s", "promote_s", "post_s", "stage1_s", "stage2_s", "stage2_tokens",
                          "hr_area", "glance_steps_run"] if c in df.columns]
    exp.write_summary("# Idea 3B: single-pass look-then-focus\n\n## Per object\n\n" + table_with_ci(df, ["method"], q, order=METHODS) +
                      "\n## By set\n\n" + table_with_ci(df, ["method", "set"], q[:3], order=METHODS) +
                      "\n## Timing (per scene)\n\n" + table_with_ci(per_scene, ["method"], t_cols, order=METHODS))


if __name__ == "__main__":
    main()
