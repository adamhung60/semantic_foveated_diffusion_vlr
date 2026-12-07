"""Idea 1: semantic foveation with several focus objects per scene (24 scenes, 2-3 objects each).

Methods (all ours_* share the scene's seed; *_df2 arms use a 512^2 draft instead of 256^2):
  full_hr_28 / full_hr_14  standard 1024^2 generation
  lr_draft                 256^2 draft, upsampled
  ours_single              foveate only the first object (what single-focus foveation does today)
  ours_max                 all phrases, current merge (max of heatmaps, one normalization + threshold)
  ours_max_matched         current merge with the same number of HR blocks as ours_pp (equal-budget control)
  ours_pp                  per-object merge (each phrase normalized + thresholded alone, union)  <- proposed
  ours_pp_t095             ours_pp with t_switch 0.95 (stronger refinement, for large near objects)
  ours_pp_bbox / _saliency ours_pp with the fov_bbox / fov_saliency LoRA (trained on multi-region masks)
  ours_pp_df2              ours_pp on a 512^2 draft (are far objects too small to find in 256^2?)
  ours_attn_df2            mask from the DiT's own text-to-image attention during the 512^2 draft
  ours_fullmask(_df2)      every token full-res in Stage 2 (best case of the two-stage design; also the
                           layout reference: OWLv2 boxes on it locate each object for coverage + crops)

Rows: one per (scene, method, object). Localization-only rows (method loc_*) compare where CLIPSeg and the
DiT attention point. See EXPERIMENTS.md (Idea 1) for hypotheses and decision rules.

    python scripts/run_multi_object.py --device cuda:0 [--smoke]
"""

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.semantic_foveation.attn_probe import AttentionProbe, phrase_token_groups, probe_heatmaps
from src.semantic_foveation.benchmark import MULTI_OBJECT_PROMPTS
from src.semantic_foveation.eval_plus import box_mask
from src.semantic_foveation.exp_common import (SceneBudget, add_common_args, coverage, crop_of, draw_boxes, jdump, load_pipeline,
                                               make_suite, overlay_mask, reference_boxes, select_scenes, sheet, steps,
                                               warmup)
from src.semantic_foveation.expkit import Experiment, table_with_ci

H = 1024
OURS = ["ours_single", "ours_max", "ours_max_matched", "ours_pp", "ours_pp_t095", "ours_pp_bbox",
        "ours_pp_saliency", "ours_pp_df2", "ours_attn_df2", "ours_fullmask", "ours_fullmask_df2"]
METHODS = ["full_hr_28", "full_hr_14", "lr_draft"] + OURS
DF2 = {"ours_pp_df2", "ours_attn_df2", "ours_fullmask_df2"}


def clipseg_maps(localizer, image, phrases, size=256):
    probs = localizer.compute_heatmaps(image, phrases)
    maps = torch.stack([localizer._min_max(p) for p in probs]).unsqueeze(1)
    return F.interpolate(maps, size=(size, size), mode="bilinear", align_corners=False).squeeze(1).cpu().numpy()


def point_hit(heat: np.ndarray, ref) -> float:
    """Pointing game: is the heatmap's maximum inside any reference box?"""
    gh, gw = heat.shape
    cy, cx = np.unravel_index(int(np.argmax(heat)), heat.shape)
    region = box_mask(np.array(ref["all"]), gh, gw, H, H)
    return float(region[cy, cx])


def main():
    parser = add_common_args(argparse.ArgumentParser())
    parser.add_argument("--t_switch", type=float, default=0.85)
    args = parser.parse_args()

    scenes = select_scenes(MULTI_OBJECT_PROMPTS, args)
    tag = "" if abs(args.t_switch - 0.85) < 1e-6 else f"_t{round(args.t_switch * 100):03d}"
    exp = Experiment("idea1_multi_object" + tag + ("_smoke" if args.smoke else ""), args, METHODS, root=args.exp_root)
    pipe = load_pipeline(args, loras=("no_fov", "random", "bbox", "saliency"))
    suite = make_suite(args)
    warmup(pipe, scenes[0]["prompt"], scenes[0]["focus_prompts"])
    h_low = H // 16 // 2
    S1, S2 = steps(args, 14), steps(args, 14)

    def infer(draft_low, phrases, merge="per_prompt", **kw):
        base = dict(selection_mode="threshold", threshold=args.mask_threshold, dilation_blocks=args.dilation_blocks)
        base.update(kw)
        return pipe.localizer.infer_mask(draft_low, phrases, target_height=H, target_width=H, merge_mode=merge, **base)

    budget = SceneBudget(args)
    for n, item in enumerate(scenes):
        pid, prompt, seed, phrases = item["id"], item["prompt"], item["seed"], item["focus_prompts"]
        if exp.is_done(pid):
            exp.log(f"skip {pid} (done)")
            continue
        if budget.exhausted():
            break
        t_scene = time.time()
        cached = pipe.encode_prompt_cached(prompt)
        R = {}  # method -> dict(image, latency, stage1, mask_s, stage2, tokens, hr_area, mask_low, mask_full)

        for st in (28, 14):
            img, t = pipe.run_single_stage_full_hr(prompt, seed=seed, num_steps=steps(args, st), cached_prompts=cached)
            R[f"full_hr_{st}"] = dict(image=img, latency=t, stage1=0.0, mask_s=0.0, stage2=t, tokens=4096,
                                      hr_area=1.0, mask_low=None, mask_full=None)

        d4 = pipe.run_stage1_draft(prompt, seed=seed, draft_factor=4, stage1_steps=S1, cached_prompts=cached)
        d2 = pipe.run_stage1_draft(prompt, seed=seed, draft_factor=2, stage1_steps=S1, cached_prompts=cached)
        # Same draft again with the attention probe attached (identical output; untimed, for the maps only).
        groups = phrase_token_groups(pipe.pipe.tokenizer, prompt, phrases)
        probe = AttentionProbe(pipe.pipe.dit, groups, grid_hw=(h_low, h_low))
        d2p = pipe.run_stage1_draft(prompt, seed=seed, draft_factor=2, stage1_steps=S1, cached_prompts=cached, probe=probe)
        probe.remove()
        probe_maps = probe.result()                       # [steps, layers, phrases, 32, 32]
        probe_overhead = d2p.stage1_time_s - d2.stage1_time_s
        attn_heat = probe_heatmaps(probe_maps)            # [phrases, 32, 32], all steps + layers averaged
        R["lr_draft"] = dict(image=d4.draft_image_upsampled, latency=d4.stage1_time_s, stage1=d4.stage1_time_s,
                             mask_s=0.0, stage2=0.0, tokens=0, hr_area=0.0, mask_low=None, mask_full=None)

        m_single = infer(d4.draft_image_low, [phrases[0]], merge="max")
        m_max = infer(d4.draft_image_low, phrases, merge="max")
        m_pp = infer(d4.draft_image_low, phrases)
        m_matched = infer(d4.draft_image_low, phrases, merge="max", selection_mode="top_k", budget_ratio=max(1e-3, m_pp.hr_block_ratio))
        m_pp2 = infer(d2.draft_image_low, phrases)
        m_attn = pipe.localizer.mask_from_heatmaps(attn_heat, target_height=H, target_width=H,
                                                   threshold=args.mask_threshold, dilation_blocks=args.dilation_blocks)

        plan = {  # method -> (draft, mask or None for full mask, lora, t_switch)
            "ours_single": (d4, m_single, "random", args.t_switch),
            "ours_max": (d4, m_max, "random", args.t_switch),
            "ours_max_matched": (d4, m_matched, "random", args.t_switch),
            "ours_pp": (d4, m_pp, "random", args.t_switch),
            "ours_pp_t095": (d4, m_pp, "random", 0.95),
            "ours_pp_bbox": (d4, m_pp, "bbox", args.t_switch),
            "ours_pp_saliency": (d4, m_pp, "saliency", args.t_switch),
            "ours_pp_df2": (d2, m_pp2, "random", args.t_switch),
            "ours_attn_df2": (d2, m_attn, "random", args.t_switch),
            "ours_fullmask": (d4, None, "random", args.t_switch),
            "ours_fullmask_df2": (d2, None, "random", args.t_switch),
        }
        for name, (draft, mk, lora, ts) in plan.items():
            img, t2 = pipe.run_stage2_refinement(
                prompt, draft, None if mk is None else mk.mask_token_grid, None if mk is None else mk.mask_full_res,
                seed=seed, stage2_steps=S2, t_switch=ts, lora_mode=lora, cached_prompts=cached)
            t_mask = 0.0 if mk is None else mk.inference_time_s
            R[name] = dict(image=img, latency=draft.stage1_time_s + t_mask + t2, stage1=draft.stage1_time_s,
                           mask_s=t_mask, stage2=t2, tokens=4096 if mk is None else mk.num_tokens,
                           hr_area=1.0 if mk is None else mk.hr_block_ratio,
                           mask_low=None if mk is None else mk.mask_low.cpu().numpy() > 0.5,
                           mask_full=None if mk is None else mk.mask_full_res.cpu().numpy() > 0.5)

        # ---- evaluation (untimed) ----
        ref4 = reference_boxes(suite, R["ours_fullmask"]["image"], phrases)
        ref2 = reference_boxes(suite, R["ours_fullmask_df2"]["image"], phrases)
        rows = []
        for method in METHODS:
            r = R[method]
            own = reference_boxes(suite, r["image"], phrases)
            ref = own if method.startswith("full_hr") else (ref2 if method in DF2 else ref4)
            img_metrics = suite.image_metrics(r["image"], prompt)
            ref_img = R["ours_fullmask_df2" if method in DF2 else "ours_fullmask"]["image"]
            lp_full = suite.lpips(r["image"], ref_img) if method.startswith("ours") else float("nan")
            for k, phrase in enumerate(phrases):
                cov, center = coverage(r["mask_low"], ref[k], H)
                box = crop_of(ref[k], H)
                obj = suite.object_metrics(r["image"], phrase, box)
                lp_crop = (suite.lpips(r["image"].crop(box), ref_img.crop(box)) if method.startswith("ours") else float("nan"))
                rows.append({
                    "id": pid, "category": item["category"], "method": method, "focus_idx": k, "focus": phrase,
                    "scale": item["focus_scales"][k], "num_foci": len(phrases),
                    "latency_s": r["latency"], "stage1_s": r["stage1"], "mask_s": r["mask_s"], "stage2_s": r["stage2"],
                    "stage2_tokens": r["tokens"], "hr_area": r["hr_area"],
                    "coverage": cov, "center_hit": center, "ref_score": ref[k]["score"],
                    "det_score": own[k]["score"], "lpips_vs_fullmask": lp_full, "focus_lpips_vs_fullmask": lp_crop,
                    "crop_box": jdump(box), "ref_boxes": jdump(ref[k]["all"]), "probe_overhead_s": probe_overhead,
                    **img_metrics, **obj,
                })
        # Localization-only rows: where does each localizer point, relative to the OWLv2 reference?
        cs4 = clipseg_maps(pipe.localizer, d4.draft_image_low, phrases, size=h_low)
        cs2 = clipseg_maps(pipe.localizer, d2.draft_image_low, phrases, size=h_low)
        for name, heats, ref in (("loc_clipseg_df4", cs4, ref4), ("loc_clipseg_df2", cs2, ref2), ("loc_attn_df2", attn_heat, ref2)):
            for k, phrase in enumerate(phrases):
                rows.append({"id": pid, "category": item["category"], "method": name, "focus_idx": k, "focus": phrase,
                             "scale": item["focus_scales"][k], "num_foci": len(phrases),
                             "point_hit": point_hit(heats[k], ref[k]), "ref_score": ref[k]["score"],
                             "n_text_tokens": len(groups[k])})

        # ---- save ----
        for method in METHODS:
            exp.save_image(pid, method, R[method]["image"], png=not args.no_png)
            if R[method]["mask_full"] is not None:
                exp.save_mask(pid, method, R[method]["mask_low"])
        exp.save_image(pid, "draft_df2", d2.draft_image_upsampled, png=False)
        exp.save_arrays(pid, probe_maps=probe_maps, clipseg_df4=cs4, clipseg_df2=cs2, attn_heat=attn_heat,
                        token_groups=np.array([len(g) for g in groups]),
                        **{f"mask_{m}": R[m]["mask_low"] for m in OURS if R[m]["mask_low"] is not None})
        show = ["full_hr_28", "lr_draft", "ours_max", "ours_pp", "ours_pp_df2", "ours_fullmask"]
        ref_full = reference_boxes(suite, R["full_hr_28"]["image"], phrases)  # Full HR has its own layout
        ref_for = lambda m: ref_full if m.startswith("full_hr") else (ref2 if m in DF2 else ref4)
        srows = [("image", [(m, draw_boxes(R[m]["image"], [b["top"] for b in ref_for(m)])) for m in show])]
        srows.append(("HR mask", [(m, overlay_mask(R[m]["image"], R[m]["mask_full"])) for m in show]))
        for k, phrase in enumerate(phrases):
            srows.append((phrase, [(m, R[m]["image"].crop(crop_of(ref_for(m)[k], H))) for m in show]))
        sheet(srows, os.path.join(exp.scene_dir(pid), "sheet.jpg"))
        exp.add_rows(rows)
        exp.finish_scene(pid, len(scenes))
        budget.tick()

        cov = {m: [f"{rw['coverage']:.2f}" for rw in rows if rw["method"] == m] for m in ("ours_max", "ours_pp", "ours_pp_df2")}
        exp.log(f"[{n + 1}/{len(scenes)}] id={pid} {item['category']} cov max={cov['ours_max']} pp={cov['ours_pp']} "
                f"pp_df2={cov['ours_pp_df2']} | tokens max={R['ours_max']['tokens']} pp={R['ours_pp']['tokens']} | "
                f"ours_pp {R['ours_pp']['latency']:.2f}s vs full_hr_14 {R['full_hr_14']['latency']:.2f}s | "
                f"scene {time.time() - t_scene:.0f}s")

    write_summary(exp)


def write_summary(exp: Experiment):
    df = exp.dataframe()
    gen = df[~df.method.str.startswith("loc_")]
    loc = df[df.method.str.startswith("loc_")]
    ours = gen[gen.method.str.startswith("ours") & ~gen.method.str.startswith("ours_fullmask")]
    focus_cols = [c for c in ["focus_topiq_nr", "focus_musiq", "focus_clip_iqa", "focus_hf", "focus_clip", "det_score",
                              "focus_lpips_vs_fullmask"] if c in gen.columns]
    per_scene = gen.drop_duplicates(["id", "method"])
    txt = ["# Idea 1: multi-object semantic foveation\n",
           f"Scenes: {gen.id.nunique()}, objects: {len(gen[gen.method == 'ours_pp'])}\n",
           "## Coverage of each object by the HR mask (OWLv2 boxes on the full-mask output)\n",
           table_with_ci(ours, ["method", "scale"], ["coverage", "center_hit"], order=OURS),
           "\nFraction of objects with coverage < 0.5 (missed objects):\n\n",
           table_with_ci(ours.assign(missed=(ours.coverage < 0.5).astype(float)), ["method", "scale"], ["missed"], order=OURS),
           "## Per-object quality (crop around each object)\n",
           table_with_ci(gen, ["method", "scale"], focus_cols, order=METHODS),
           "## Whole image, latency and tokens (per scene)\n",
           table_with_ci(per_scene, ["method"], [c for c in ["latency_s", "stage2_tokens", "hr_area", "pickscore", "full_clip",
                                                            "lpips_vs_fullmask"] if c in per_scene.columns], order=METHODS),
           "## Localization: pointing game (heatmap maximum inside the object's OWLv2 box)\n",
           table_with_ci(loc, ["method", "scale"], ["point_hit"]) if len(loc) else "(none)\n"]
    # Decision rule (EXPERIMENTS.md, Idea 1)
    try:
        far = ours[ours.scale == "far"]
        c_pp = far[far.method == "ours_pp"].coverage.mean()
        c_max = far[far.method == "ours_max"].coverage.mean()
        verdict = [f"\n## Verdict (automatic)\n", f"- Far-object coverage: ours_max {c_max:.2f} -> ours_pp {c_pp:.2f}."]
        q = "focus_topiq_nr" if "focus_topiq_nr" in gen.columns else "focus_clip_iqa"
        fq = gen[gen.scale == "far"].groupby("method")[q].mean()
        verdict.append(f"- Far-object {q}: " + ", ".join(f"{m} {fq[m]:.3f}" for m in
                       ["full_hr_28", "ours_max", "ours_max_matched", "ours_pp", "ours_pp_bbox", "ours_pp_df2", "ours_fullmask"] if m in fq))
        if c_pp >= 0.8:
            verdict.append("- Coverage OK -> compare quality vs ours_fullmask: if close, multi-region works without retraining.")
        else:
            verdict.append("- Coverage < 0.8 even per-object -> localizer is the bottleneck (see df2 / attention rows).")
        txt += verdict
    except Exception as e:
        txt.append(f"\n(verdict failed: {e})\n")
    exp.write_summary("\n".join(txt) + "\n")


if __name__ == "__main__":
    main()
