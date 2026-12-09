"""Idea 3A: 2K detail where it matters, at roughly the cost of a standard 1K image.

Ours at 2048^2: 512^2 draft -> CLIPSeg mask -> Stage 2 on a 128x128 token grid where the focus region is
full-res (2048^2 detail) and the periphery is half-res (1024^2, the model's native resolution).

Methods:
  full_hr_2k_28       2048^2 generation, 28 steps (quality reference; ~5x our cost)
  full_hr_2k_14       2048^2, 14 steps (fair-step baseline; first --fair14_n scenes only)
  full_hr_1k_bicubic  standard 1024^2 (28 steps) upscaled 2x bicubic
  full_hr_1k_sr       standard 1024^2 (28 steps) upscaled 2x with Real-ESRGAN x2plus (the obvious competitor)
  ours_2k             semantic foveation at 2048^2

Metrics: focus-crop IQA at native 2K scale (own OWLv2 box per image), periphery IQA on image corners away from
the object, PickScore, latency.

    python scripts/run_hires2k.py --gate        # 2 scenes, full_hr_2k_28 + ours_2k only: look before running
    python scripts/run_hires2k.py               # 24 scenes
"""

import argparse
import os
import sys
import time
import urllib.request

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.semantic_foveation.benchmark import BENCHMARK_PROMPTS, LARGE_SUBJECT_PROMPTS, MULTI_OBJECT_PROMPTS
from src.semantic_foveation.exp_common import (SceneBudget, add_common_args, crop_of, draw_boxes, jdump, load_pipeline, make_suite,
                                               overlay_mask, reference_boxes, select_scenes, sheet, steps, sync, warmup)
from src.semantic_foveation.expkit import Experiment, table_with_ci

H2, H1 = 2048, 1024
METHODS = ["full_hr_2k_28", "full_hr_2k_14", "full_hr_1k_bicubic", "full_hr_1k_sr", "ours_2k"]
SR_URL = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth"


def scene_list():
    """12 small-object + 6 large-subject + 6 near/far multi-object scenes, with their t_switch."""
    out = []
    for s in BENCHMARK_PROMPTS[:12]:
        out.append(dict(s, phrases=[s["focus_prompt"]], t_switch=0.85, set="small"))
    for s in LARGE_SUBJECT_PROMPTS[:6]:
        out.append(dict(s, phrases=[s["focus_prompt"]], t_switch=0.95, set="large"))
    for s in [m for m in MULTI_OBJECT_PROMPTS if m["category"] == "near_far"][:6]:
        out.append(dict(s, phrases=s["focus_prompts"], t_switch=0.85, set="multi"))
    return out


class Upscaler:
    def __init__(self, device):
        from spandrel import ModelLoader

        path = os.path.expanduser("~/.cache/sfd/RealESRGAN_x2plus.pth")
        if not os.path.exists(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            urllib.request.urlretrieve(SR_URL, path)
        self.model = ModelLoader().load_from_file(path).to(device).eval()
        self.device = device

    @torch.no_grad()
    def __call__(self, image):
        from PIL import Image

        x = torch.from_numpy(np.asarray(image.convert("RGB"), dtype=np.float32) / 255).permute(2, 0, 1)[None].to(self.device)
        y = self.model(x).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()
        return Image.fromarray((y * 255 + 0.5).astype(np.uint8))


def corner_boxes(size: int, crop: int = 512):
    return [(0, 0, crop, crop), (size - crop, 0, size, crop), (0, size - crop, crop, size), (size - crop, size - crop, size, size)]


def overlap(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / float((a[2] - a[0]) * (a[3] - a[1]))


def main():
    parser = add_common_args(argparse.ArgumentParser())
    parser.add_argument("--gate", action="store_true", help="2 scenes, full_hr_2k_28 + ours_2k only")
    parser.add_argument("--t_switch", type=float, default=0.95, help="Stage-2 re-noise level for all sets")
    parser.add_argument("--fair14_n", type=int, default=10, help="run full_hr_2k_14 on the first N scenes")
    args = parser.parse_args()

    scenes = select_scenes(scene_list(), args)
    if args.gate:
        scenes = [s for s in scenes if s["set"] in ("small", "multi")][:1] + [s for s in scenes if s["set"] == "large"][:1]
    name = "idea3a_hires2k" + ("_gate" if args.gate else "") + ("_smoke" if args.smoke else "")
    exp = Experiment(name, args, METHODS, root=args.exp_root)
    pipe = load_pipeline(args)
    suite = make_suite(args)
    up = None if args.gate else Upscaler(args.device)
    warmup(pipe, scenes[0]["prompt"], scenes[0]["phrases"], height=H2)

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
        img, t = pipe.run_single_stage_full_hr(prompt, seed=seed, num_steps=steps(args, 28), cached_prompts=cached,
                                               target_height=H2, target_width=H2)
        R["full_hr_2k_28"] = dict(image=img, latency=t, tokens=(H2 // 16) ** 2, hr_area=1.0, mask=None)
        if not args.gate and n < args.fair14_n:
            img, t = pipe.run_single_stage_full_hr(prompt, seed=seed, num_steps=steps(args, 14), cached_prompts=cached,
                                                   target_height=H2, target_width=H2)
            R["full_hr_2k_14"] = dict(image=img, latency=t, tokens=(H2 // 16) ** 2, hr_area=1.0, mask=None)
        if not args.gate:
            img1k, t1k = pipe.run_single_stage_full_hr(prompt, seed=seed, num_steps=steps(args, 28), cached_prompts=cached)
            from PIL import Image

            t0 = time.perf_counter()
            R["full_hr_1k_bicubic"] = dict(image=img1k.resize((H2, H2), Image.Resampling.BICUBIC),
                                           latency=t1k + time.perf_counter() - t0, tokens=(H1 // 16) ** 2, hr_area=float("nan"), mask=None)
            sync()
            t0 = time.perf_counter()
            sr = up(img1k)
            sync()
            R["full_hr_1k_sr"] = dict(image=sr, latency=t1k + time.perf_counter() - t0, tokens=(H1 // 16) ** 2,
                                      hr_area=float("nan"), mask=None)

        d = pipe.run_stage1_draft(prompt, seed=seed, draft_factor=4, stage1_steps=steps(args, 14), cached_prompts=cached,
                                  target_height=H2, target_width=H2)
        mk = pipe.localizer.infer_mask(d.draft_image_low, phrases, target_height=H2, target_width=H2,
                                       selection_mode="threshold", threshold=args.mask_threshold,
                                       dilation_blocks=args.dilation_blocks, merge_mode="per_prompt")
        img, t2 = pipe.run_stage2_refinement(prompt, d, mk.mask_token_grid, mk.mask_full_res, seed=seed,
                                             stage2_steps=steps(args, 14), t_switch=args.t_switch, lora_mode="random",
                                             cached_prompts=cached, target_height=H2, target_width=H2)
        R["ours_2k"] = dict(image=img, latency=d.stage1_time_s + mk.inference_time_s + t2, tokens=mk.num_tokens,
                            hr_area=mk.hr_block_ratio, mask=mk.mask_low.cpu().numpy() > 0.5,
                            stage1=d.stage1_time_s, stage2=t2)

        rows = []
        for method, r in R.items():
            own = reference_boxes(suite, r["image"], phrases)
            im = suite.image_metrics(r["image"], prompt)
            boxes = [crop_of(o, H2) for o in own]
            periph = [c for c in corner_boxes(H2) if all(overlap(c, b) < 0.1 for b in boxes)]
            p_scores = [suite.object_metrics(r["image"], "background", c) for c in periph]
            pm = {}
            for key in (p_scores[0].keys() if p_scores else []):
                if key != "focus_clip":
                    pm[key.replace("focus_", "periph_")] = float(np.mean([p[key] for p in p_scores]))
            for k, phrase in enumerate(phrases):
                rows.append({"id": pid, "set": item["set"], "method": method, "focus_idx": k, "focus": phrase,
                             "latency_s": r["latency"], "stage2_tokens": r["tokens"], "hr_area": r["hr_area"],
                             "det_score": own[k]["score"], "crop_box": jdump(boxes[k]), "n_periph_crops": len(periph),
                             **im, **pm, **suite.object_metrics(r["image"], phrase, boxes[k])})
            exp.save_image(pid, method, r["image"], png=not args.no_png)
            if r["mask"] is not None:
                exp.save_mask(pid, method, r["mask"])
        exp.save_image(pid, "draft", d.draft_image_upsampled, png=False)

        show = [m for m in METHODS if m in R]
        ref = reference_boxes(suite, R["ours_2k"]["image"], phrases)
        srows = [("image", [(m, draw_boxes(R[m]["image"], [b["top"] for b in ref], width=12)) for m in show]),
                 ("HR mask", [("ours_2k", overlay_mask(R["ours_2k"]["image"], R["ours_2k"]["mask"]))])]
        for k, phrase in enumerate(phrases):  # same crop window on every method (layouts differ for full_hr_2k)
            srows.append((phrase, [(m, R[m]["image"].crop(crop_of(ref[k], H2))) for m in show]))
        sheet(srows, os.path.join(exp.scene_dir(pid), "sheet.jpg"), thumb=400)
        exp.add_rows(rows)
        exp.finish_scene(pid, len(scenes))
        budget.tick()
        exp.log(f"[{n + 1}/{len(scenes)}] id={pid} ({item['set']}) " +
                " ".join(f"{m}={R[m]['latency']:.1f}s" for m in show) +
                f" | ours tokens={R['ours_2k']['tokens']} hr_area={R['ours_2k']['hr_area']:.3f} | scene {time.time() - t_scene:.0f}s")

    df = exp.dataframe()
    q = [c for c in ["focus_topiq_nr", "focus_musiq", "focus_clip_iqa", "focus_hf", "det_score",
                     "periph_topiq_nr", "periph_musiq", "periph_hf"] if c in df.columns]
    per_scene = df.drop_duplicates(["id", "method"])
    exp.write_summary("# Idea 3A: 2K detail at ~1K cost\n\n## Per object (native 2K crops)\n\n" +
                      table_with_ci(df, ["method"], q, order=METHODS) +
                      "\n## By prompt set\n\n" + table_with_ci(df, ["method", "set"], q[:2], order=METHODS) +
                      "\n## Per scene\n\n" + table_with_ci(per_scene, ["method"], [c for c in ["latency_s", "stage2_tokens",
                      "hr_area", "pickscore", "full_clip"] if c in df.columns], order=METHODS))


if __name__ == "__main__":
    main()
