"""Helpers shared by the experiment scripts (scripts/run_*.py)."""

import json
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw
import torch

from .eval_plus import EvalSuite, box_mask, square_box

COLORS = [(255, 64, 64), (64, 160, 255), (64, 220, 96), (255, 200, 0)]


def add_common_args(parser):
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--smoke", action="store_true", help="1 scene, 2 steps everywhere: checks the whole script runs")
    parser.add_argument("--num_scenes", type=int, default=None)
    parser.add_argument("--ids", type=int, nargs="*", default=None)
    parser.add_argument("--exp_root", type=str, default="outputs/experiments")
    parser.add_argument("--no_pickscore", action="store_true")
    parser.add_argument("--no_png", action="store_true", help="skip lossless PNG copies")
    parser.add_argument("--mask_threshold", type=float, default=0.5)
    parser.add_argument("--dilation_blocks", type=int, default=2)
    parser.add_argument("--max_new_scenes", type=int, default=None,
                        help="exit after this many newly finished scenes (session.sh restarts the script; "
                             "a fresh process sidesteps slow host-RAM growth that OOM-killed a long run)")
    return parser


class SceneBudget:
    """Counts newly finished scenes; `exhausted()` tells a script loop to stop (results are already saved)."""

    def __init__(self, args):
        self.limit, self.n = getattr(args, "max_new_scenes", None), 0

    def tick(self):
        self.n += 1

    def exhausted(self) -> bool:
        return self.limit is not None and self.n >= self.limit


def select_scenes(all_scenes: List[Dict], args) -> List[Dict]:
    scenes = list(all_scenes)
    if args.ids:
        scenes = [s for s in scenes if s["id"] in set(args.ids)]
    if args.num_scenes is not None:
        scenes = scenes[: args.num_scenes]
    if args.smoke:
        scenes = scenes[:1]
    return scenes


def steps(args, n: int) -> int:
    """Step count, reduced to 2 in smoke mode."""
    return 2 if args.smoke else n


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def load_pipeline(args, loras: Sequence[str] = ("no_fov", "random")):
    """The real pipeline, or a fake one when SFD_FAKE_PIPE=1 (CPU dry runs of the scripts, see tests/fake_pipe.py)."""
    import os

    if os.environ.get("SFD_FAKE_PIPE") == "1":
        import sys

        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tests"))
        from fake_pipe import FakePipeline

        return FakePipeline(device=args.device)
    from .pipeline import SemanticFoveatedPipeline

    pipe = SemanticFoveatedPipeline(device=args.device, offload_text_encoder=True)
    for m in loras:
        pipe._preload_lora_deltas(m)
    return pipe


def warmup(pipe, prompt: str, phrases, height: int = 1024):
    """Compile kernels / allocate memory before anything is timed."""
    cached = pipe.encode_prompt_cached(prompt)
    s1 = pipe.run_stage1_draft(prompt, seed=0, draft_factor=4, stage1_steps=2, cached_prompts=cached,
                               target_height=height, target_width=height)
    mk = pipe.localizer.infer_mask(s1.draft_image_low, phrases, target_height=height, target_width=height,
                                   selection_mode="threshold", threshold=0.5, dilation_blocks=2, merge_mode="per_prompt")
    pipe.run_stage2_refinement(prompt, s1, mk.mask_token_grid, mk.mask_full_res, stage2_steps=2, t_switch=0.85,
                               lora_mode="random", cached_prompts=cached, target_height=height, target_width=height)
    pipe.run_single_stage_full_hr(prompt, num_steps=2, cached_prompts=cached, target_height=height, target_width=height)
    sync()


def make_suite(args) -> EvalSuite:
    return EvalSuite(device=args.device, use_pickscore=not args.no_pickscore)


def reference_boxes(suite: EvalSuite, image: Image.Image, phrases: List[str], rel: float = 0.5, cap: int = 5):
    """Per phrase: dict(top=[x0,y0,x1,y1], score=float, all=[[...], ...]).

    `all` keeps every box with score >= rel * top score (max `cap`) so a phrase with several instances
    ("two hikers", "zebras") is covered by all of them.
    """
    out = []
    for boxes, scores in suite.detect(image, phrases):
        if len(scores) == 0:
            w, h = image.size
            out.append({"top": [0, 0, w, h], "score": 0.0, "all": [[0, 0, w, h]]})
            continue
        keep = [i for i in range(len(scores)) if scores[i] >= rel * scores[0]][:cap]
        out.append({"top": [float(v) for v in boxes[0]], "score": float(scores[0]),
                    "all": [[float(v) for v in boxes[i]] for i in keep]})
    return out


def coverage(mask_low: Optional[np.ndarray], ref: Dict, img_size: int) -> Tuple[float, float]:
    """(area fraction of the reference boxes on the block grid inside the HR mask, fraction of box centres inside)."""
    if mask_low is None:
        return float("nan"), float("nan")
    gh, gw = mask_low.shape
    region = box_mask(np.array(ref["all"]), gh, gw, img_size, img_size)
    frac = float((region & mask_low).sum()) / max(1, int(region.sum()))
    hits = []
    for x0, y0, x1, y1 in ref["all"]:
        cy = min(gh - 1, int((y0 + y1) / 2 / img_size * gh))
        cx = min(gw - 1, int((x0 + x1) / 2 / img_size * gw))
        hits.append(bool(mask_low[cy, cx]))
    return frac, float(np.mean(hits))


def crop_of(ref: Dict, img_size: int) -> Tuple[int, int, int, int]:
    return square_box(ref["top"], img_size, img_size)


def overlay_mask(image: Image.Image, mask_full: Optional[np.ndarray], color=(255, 200, 0), alpha=0.45) -> Image.Image:
    if mask_full is None:
        return image.convert("RGB")
    base = np.asarray(image.convert("RGB"), dtype=np.float32)
    m = np.asarray(Image.fromarray((mask_full > 0.5).astype(np.uint8) * 255).resize(image.size), dtype=np.float32)[..., None] / 255 * alpha
    return Image.fromarray((base * (1 - m) + np.array(color, np.float32) * m).astype(np.uint8))


def draw_boxes(image: Image.Image, boxes: Sequence[Sequence[float]], width: int = 6) -> Image.Image:
    img = image.convert("RGB").copy()
    d = ImageDraw.Draw(img)
    for k, box in enumerate(boxes):
        d.rectangle([float(v) for v in box], outline=COLORS[k % len(COLORS)], width=width)
    return img


def sheet(rows, out_path: str, thumb: int = 320, label_h: int = 24):
    """rows: list of (row label, [(caption, image), ...]) -> one JPEG contact sheet."""
    ncol = max(len(r[1]) for r in rows)
    out = Image.new("RGB", (ncol * thumb, len(rows) * (thumb + label_h)), "white")
    d = ImageDraw.Draw(out)
    for r, (label, cells) in enumerate(rows):
        y = r * (thumb + label_h)
        for c, (cap, img) in enumerate(cells):
            out.paste(img.convert("RGB").resize((thumb, thumb)), (c * thumb, y + label_h))
            d.text((c * thumb + 4, y + 5), f"{label}: {cap}"[:52], fill="black")
    out.save(out_path, quality=90)


def jdump(x) -> str:
    return json.dumps(x, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
