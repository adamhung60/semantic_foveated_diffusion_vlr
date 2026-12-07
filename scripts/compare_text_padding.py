"""Padded (512 text tokens) vs shorter text conditioning.

Text modes (--modes): "padded" (512 tokens, original), "trimmed" (real prompt tokens only), and
"padN" (pad to N tokens instead of 512, e.g. pad128). "padded" is always run first as the reference.

For each prompt and each text mode, runs Full HR (at one or more step counts) and ours with the same
seeds, and records:
  - latency (median of --repeats runs after a warmup) and the number of text tokens the DiT sees
  - the usual focus-region metrics (CLIP-IQA, HF energy, focus CLIP, full CLIP)
  - psnr_vs_padded: how much the trimmed image differs from the padded one (inf = identical)

Outputs: per-prompt images + a side-by-side sheet in --output_dir, and one CSV row per (prompt, mode, method).

    python scripts/compare_text_padding.py --device cuda:0
"""

import argparse
import json
import os
import statistics
import sys

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.semantic_foveation.benchmark import PROMPT_SETS
from src.semantic_foveation.metrics import SemanticEvaluator, focus_box_from_heatmap
from src.semantic_foveation.pipeline import SemanticFoveatedPipeline

def parse_modes(names):
    """Map mode names to text_pad_to values (None = original 512 padding)."""
    modes = {"padded": None}
    for name in names:
        if name == "padded":
            continue
        if name == "trimmed":
            modes[name] = 0
        elif name.startswith("pad") and name[3:].isdigit():
            modes[name] = int(name[3:])
        else:
            raise ValueError(f"Unknown text mode {name!r}: use padded, trimmed or padN (e.g. pad128)")
    return modes


def psnr(a: Image.Image, b: Image.Image) -> float:
    x = np.asarray(a.convert("RGB"), dtype=np.float64)
    y = np.asarray(b.convert("RGB"), dtype=np.float64)
    mse = np.mean((x - y) ** 2)
    return float("inf") if mse == 0 else float(10 * np.log10(255.0 ** 2 / mse))


def contact_sheet(rows, mode_names, out_path, thumb=384):
    """rows: list of (label, [image per mode in mode_names order])."""
    label_h = 28
    sheet = Image.new("RGB", (len(mode_names) * thumb, len(rows) * (thumb + label_h)), "white")
    draw = ImageDraw.Draw(sheet)
    for r, (label, imgs) in enumerate(rows):
        y = r * (thumb + label_h)
        draw.text((6, y + 6), f"{label}: " + " | ".join(mode_names) + " (left to right)", fill="black")
        for c, img in enumerate(imgs):
            sheet.paste(img.resize((thumb, thumb)), (c * thumb, y + label_h))
    sheet.save(out_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--output_dir", type=str, default="outputs/text_padding")
    parser.add_argument("--out_csv", type=str, default="results/text_padding_comparison.csv")
    parser.add_argument("--prompt_set", type=str, default="small", choices=list(PROMPT_SETS))
    parser.add_argument("--prompt_ids", type=int, nargs="+", default=[0, 15, 30, 45, 52, 7, 22, 37])
    parser.add_argument("--full_hr_steps", type=int, nargs="+", default=[28, 14])
    parser.add_argument("--draft_factor", type=int, default=4)
    parser.add_argument("--stage1_steps", type=int, default=14)
    parser.add_argument("--stage2_steps", type=int, default=14)
    parser.add_argument("--t_switch", type=float, default=0.85)
    parser.add_argument("--repeats", type=int, default=3, help="Timed runs per configuration (median reported)")
    parser.add_argument("--low_vram", action="store_true")
    parser.add_argument("--modes", type=str, nargs="+", default=["padded", "trimmed"],
                        help="Text modes: padded (512), trimmed, padN (e.g. pad128). padded is always included.")
    args = parser.parse_args()
    MODES = parse_modes(args.modes)

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_csv)), exist_ok=True)

    pipe = SemanticFoveatedPipeline(device=args.device, offload_text_encoder=True, low_vram=args.low_vram)
    evaluator = SemanticEvaluator(device=args.device)
    for m in ["no_fov", "random"]:
        pipe._preload_lora_deltas(m)
    mask_kw = dict(selection_mode="threshold", threshold=0.5, dilation_blocks=2)

    def run_ours(prompt, focus, seed, cached):
        s1 = pipe.run_stage1_draft(prompt, seed=seed, draft_factor=args.draft_factor,
                                   stage1_steps=args.stage1_steps, cached_prompts=cached)
        mask = pipe.localizer.infer_mask(s1.draft_image_low, focus, **mask_kw)
        img, t2 = pipe.run_stage2_refinement(
            prompt, s1, mask.mask_token_grid, mask.mask_full_res, seed=seed,
            stage2_steps=args.stage2_steps, t_switch=args.t_switch, lora_mode="random", cached_prompts=cached,
        )
        return img, s1, mask, t2

    # Warm up both text modes (kernels get tuned per sequence length).
    warm = PROMPT_SETS[args.prompt_set][0]
    for pad_to in MODES.values():
        cached = pipe.encode_prompt_cached(warm["prompt"], text_pad_to=pad_to)
        run_ours(warm["prompt"], warm["focus_prompt"], warm["seed"], cached)
        pipe.run_single_stage_full_hr(warm["prompt"], num_steps=2, cached_prompts=cached)

    records = []
    for idx, pid in enumerate(args.prompt_ids):
        item = next(p for p in PROMPT_SETS[args.prompt_set] if p["id"] == pid)
        prompt, focus, seed = item["prompt"], item["focus_prompt"], item["seed"]
        p_dir = os.path.join(args.output_dir, f"{pid:03d}")
        os.makedirs(p_dir, exist_ok=True)
        images = {}  # (mode, method) -> image

        for mode, pad_to in MODES.items():
            cached = pipe.encode_prompt_cached(prompt, text_pad_to=pad_to)
            text_pos, text_neg = pipe.last_text_lens

            for steps in args.full_hr_steps:
                times = []
                for _ in range(args.repeats):
                    img, t = pipe.run_single_stage_full_hr(prompt, seed=seed, num_steps=steps, cached_prompts=cached)
                    times.append(t)
                method = f"full_hr_{steps}"
                images[(mode, method)] = img
                box = focus_box_from_heatmap(
                    pipe.localizer.infer_mask(img, focus, **mask_kw).heatmap_full.cpu().numpy())
                records.append({
                    "id": pid, "mode": mode, "method": method, "text_tokens": text_pos, "neg_text_tokens": text_neg,
                    "latency_s": statistics.median(times), "stage1_s": 0.0, "mask_s": 0.0,
                    "stage2_s": statistics.median(times), "stage2_tokens": 4096, "hr_area": float("nan"),
                    "box": json.dumps(box), **evaluator.evaluate(img, prompt, focus, box),
                })

            runs = [run_ours(prompt, focus, seed, cached) for _ in range(args.repeats)]
            img, s1, mask, _ = runs[-1]
            t_s1 = statistics.median(r[1].stage1_time_s for r in runs)
            t_mask = statistics.median(r[2].inference_time_s for r in runs)
            t_s2 = statistics.median(r[3] for r in runs)
            total = statistics.median(r[1].stage1_time_s + r[2].inference_time_s + r[3] for r in runs)
            images[(mode, "ours")] = img
            box = focus_box_from_heatmap(mask.heatmap_full.cpu().numpy())
            records.append({
                "id": pid, "mode": mode, "method": "ours", "text_tokens": text_pos, "neg_text_tokens": text_neg,
                "latency_s": total, "stage1_s": t_s1, "mask_s": t_mask, "stage2_s": t_s2,
                "stage2_tokens": mask.num_tokens, "hr_area": mask.hr_block_ratio,
                "box": json.dumps(box), **evaluator.evaluate(img, prompt, focus, box),
            })

        for (mode, method), img in images.items():
            img.save(os.path.join(p_dir, f"{mode}_{method}.png"))
        methods = sorted({m for _, m in images})
        for rec in records:
            if rec["id"] == pid:
                rec["psnr_vs_padded"] = psnr(images[("padded", rec["method"])], images[(rec["mode"], rec["method"])])
        mode_names = list(MODES)
        contact_sheet([(m, [images[(mode, m)] for mode in mode_names]) for m in methods], mode_names,
                      os.path.join(p_dir, "text_modes.jpg"))

        cur = {(r["mode"], r["method"]): r for r in records if r["id"] == pid}
        fh = f"full_hr_{args.full_hr_steps[0]}"
        parts = [f"{mode}: {cur[(mode, 'ours')]['text_tokens']} tok, ours {cur[(mode, 'ours')]['latency_s']:.2f}s, "
                 f"{fh} {cur[(mode, fh)]['latency_s']:.2f}s" for mode in mode_names]
        print(f"[{idx + 1}/{len(args.prompt_ids)}] id={pid} | " + " | ".join(parts), flush=True)
        pd.DataFrame(records).to_csv(args.out_csv, index=False)

    df = pd.DataFrame(records)
    df.to_csv(args.out_csv, index=False)

    cols = ["text_tokens", "latency_s", "stage1_s", "stage2_s", "stage2_tokens",
            "focus_clip_iqa", "focus_hf", "focus_clip", "full_clip"]
    print("\n=== Means by method and text mode ===")
    print(df.groupby(["method", "mode"])[cols].mean().round(3).to_string())

    print("\n=== Speedup of ours vs each Full HR baseline (ratio of mean latencies) ===")
    for mode in MODES:
        sub = df[df["mode"] == mode].groupby("method")["latency_s"].mean()
        print(mode, {f"vs {m}": round(sub[m] / sub["ours"], 2) for m in sub.index if m != "ours"})

    print("\n=== How much each mode changed the images (PSNR vs padded, dB; higher = more similar) ===")
    print(df[df["mode"] != "padded"].groupby(["method", "mode"])["psnr_vs_padded"].describe()[["mean", "min", "max"]]
          .round(2).to_string())
    print(f"\nImages and side-by-side sheets: {args.output_dir}/<id>/text_modes.jpg")


if __name__ == "__main__":
    main()
