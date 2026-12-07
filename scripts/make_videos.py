"""Denoising-trajectory videos for showcase scenes (separate pass: timings here are meaningless).

At every model evaluation we decode the model's current clean-image estimate x0 = x_t - sigma * v.
  --kind idea1   left: Full HR 28 steps | right: ours_pp (draft 14 steps, then mask, then refine 14 steps)
  --kind idea3b  left: two-stage ts_14_14 | right: single pass sp_0.90_14 (glance, look, focus)

    python scripts/make_videos.py --kind idea1  --exp_dir outputs/experiments/<date>_idea1_multi_object --ids 200 202 214 219
    python scripts/make_videos.py --kind idea3b --exp_dir outputs/experiments/<date>_idea3b_single_pass --ids 200 0 7
"""

import argparse
import os
import sys

import numpy as np
from PIL import Image, ImageDraw
import torch
from einops import rearrange

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.semantic_foveation.benchmark import BENCHMARK_PROMPTS, LARGE_SUBJECT_PROMPTS, MULTI_OBJECT_PROMPTS
from src.semantic_foveation.exp_common import load_pipeline

H = 1024
PANEL = 640


class Recorder:
    """Collects decoded x0 previews; `decoder(stage, x0)` must be set before each run."""

    def __init__(self, pipe):
        self.pipe, self.frames, self.decoder, self.mask_full = pipe, [], None, None

    def __call__(self, stage, step, sigma, latents, v):
        x0 = latents - sigma * v
        img = self.decoder(stage, x0).resize((PANEL, PANEL), Image.Resampling.BICUBIC)
        if self.mask_full is not None and stage in ("stage2",):
            img = outline(img, self.mask_full)
        self.frames.append((img, f"{stage} step {step + 1}  sigma={sigma:.2f}"))


def outline(img, mask_full):
    m = np.asarray(Image.fromarray((mask_full > 0.5).astype(np.uint8) * 255).resize(img.size, Image.NEAREST)) > 0
    edge = m ^ np.roll(m, 1, 0) | m ^ np.roll(m, 1, 1)
    arr = np.asarray(img.convert("RGB")).copy()
    arr[edge] = (255, 200, 0)
    return Image.fromarray(arr)


def decode_grid(pipe, x0, hw):
    sp = rearrange(x0, "B (H W) C -> B C H W", H=hw, W=hw)
    return pipe.pipe.vae_output_to_image(pipe.pipe.vae.decode(sp))


def compose(left, right, titles, out_path, fps=4):
    import imageio.v2 as imageio

    n = max(len(left), len(right))
    left = left + [left[-1]] * (n - len(left) + fps * 2)   # hold the final frame 2 s
    right = right + [right[-1]] * (n - len(right) + fps * 2)
    w = imageio.get_writer(out_path, fps=fps, codec="libx264", quality=8, macro_block_size=16)
    for (li, lc), (ri, rc) in zip(left, right):
        canvas = Image.new("RGB", (2 * PANEL, PANEL + 56), "black")
        canvas.paste(li, (0, 56))
        canvas.paste(ri, (PANEL, 56))
        d = ImageDraw.Draw(canvas)
        d.text((8, 6), titles[0], fill="white")
        d.text((PANEL + 8, 6), titles[1], fill="white")
        d.text((8, 28), lc, fill=(200, 200, 200))
        d.text((PANEL + 8, 28), rc, fill=(200, 200, 200))
        w.append_data(np.asarray(canvas))
    w.close()
    print(out_path, flush=True)


def scene(pid):
    for s in MULTI_OBJECT_PROMPTS:
        if s["id"] == pid:
            return s["prompt"], s["seed"], s["focus_prompts"]
    for s in BENCHMARK_PROMPTS + LARGE_SUBJECT_PROMPTS:
        if s["id"] == pid:
            return s["prompt"], s["seed"], [s["focus_prompt"]]
    raise KeyError(pid)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kind", choices=["idea1", "idea3b"], required=True)
    p.add_argument("--exp_dir", required=True)
    p.add_argument("--ids", type=int, nargs="+", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    n = (lambda k: 2) if args.smoke else (lambda k: k)
    os.makedirs(os.path.join(args.exp_dir, "videos"), exist_ok=True)
    pipe = load_pipeline(args)
    rec = Recorder(pipe)
    kw = dict(selection_mode="threshold", threshold=0.5, dilation_blocks=2, merge_mode="per_prompt", target_height=H, target_width=H)

    for pid in args.ids:
        prompt, seed, phrases = scene(pid)
        cached = pipe.encode_prompt_cached(prompt)
        tracks = []
        for side in ("left", "right"):
            rec.frames, rec.mask_full = [], None
            two_stage = (args.kind == "idea1" and side == "right") or (args.kind == "idea3b" and side == "left")
            if args.kind == "idea1" and side == "left":
                rec.decoder = lambda st, x0: decode_grid(pipe, x0, 64)
                pipe.run_single_stage_full_hr(prompt, seed=seed, num_steps=n(28), cached_prompts=cached, step_callback=rec)
            elif two_stage:
                rec.decoder = lambda st, x0: decode_grid(pipe, x0, 16)
                d = pipe.run_stage1_draft(prompt, seed=seed, draft_factor=4, stage1_steps=n(14), cached_prompts=cached, step_callback=rec)
                mk = pipe.localizer.infer_mask(d.draft_image_low, phrases, **kw)
                rec.mask_full = mk.mask_full_res.cpu().numpy()
                rec.decoder = lambda st, x0, mk=mk: pipe.decode_fov(x0, mk.mask_token_grid, mk.mask_full_res, H, H)
                pipe.run_stage2_refinement(prompt, d, mk.mask_token_grid, mk.mask_full_res, seed=seed, stage2_steps=n(14),
                                           t_switch=0.95, lora_mode="random", cached_prompts=cached, step_callback=rec)
            else:  # single pass
                state = {}

                def dec(st, x0):
                    if st == "glance":
                        return decode_grid(pipe, x0, 32)
                    m = state["mask"]
                    return pipe.decode_fov(x0, m.mask_token_grid, m.mask_full_res, H, H)

                def mask_fn(preview, _maps):
                    state["mask"] = pipe.localizer.infer_mask(preview, phrases, **kw)
                    rec.mask_full = state["mask"].mask_full_res.cpu().numpy()
                    return state["mask"]

                rec.decoder = dec
                pipe.run_single_pass(prompt, phrases, seed=seed, glance_steps=n(14), switch_sigma=0.90, post_steps=n(14),
                                     cached_prompts=cached, mask_fn=mask_fn, step_callback=rec)
            tracks.append(list(rec.frames))
        titles = (["Full HR, 28 steps", "Ours: draft -> mask -> foveated refine"] if args.kind == "idea1"
                  else ["Two-stage (draft 14 + refine 14)", "Single pass: glance -> look -> focus"])
        compose(tracks[0], tracks[1], titles, os.path.join(args.exp_dir, "videos", f"{pid:03d}_{args.kind}.mp4"))
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
