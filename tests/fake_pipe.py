"""CPU stand-in for SemanticFoveatedPipeline, used only to dry-run the experiment scripts before a GPU session.

Same method signatures and return types as the real pipeline; images are synthetic (smooth colour fields with
a few shapes), the localizer is the real CLIPSeg and the tokenizer is the real Qwen3 tokenizer, so masks,
evaluation, CSVs, summaries and viewers are all exercised. Enable with SFD_FAKE_PIPE=1.
"""

import hashlib
import time

import numpy as np
from PIL import Image, ImageDraw
import torch

from src.semantic_foveation.localizer import CLIPSegLocalizer
from src.semantic_foveation.pipeline import Stage1Output


def _img(prompt: str, seed: int, size: int, sharp: float = 1.0) -> Image.Image:
    h = int(hashlib.md5(f"{prompt}{seed}".encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(h)
    yy, xx = np.mgrid[0:size, 0:size] / size
    base = np.stack([0.4 + 0.3 * np.sin(6 * xx + rng.random() * 6), 0.5 + 0.3 * np.cos(5 * yy), 0.5 + 0.2 * xx], -1)
    img = Image.fromarray((base * 255).astype(np.uint8))
    d = ImageDraw.Draw(img)
    for _ in range(4):
        x, y, r = rng.random() * size, rng.random() * size, (0.05 + rng.random() * 0.1) * size
        d.ellipse([x - r, y - r, x + r, y + r], fill=tuple(int(v) for v in rng.integers(0, 255, 3)))
    if sharp > 0:
        arr = np.asarray(img).astype(np.float32) + rng.normal(0, 12 * sharp, (size, size, 3))
        img = Image.fromarray(arr.clip(0, 255).astype(np.uint8))
    return img


class _Tok:
    pass


class _Inner:
    def __init__(self):
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained("black-forest-labs/FLUX.2-klein-base-4B", subfolder="tokenizer")
        self.dit = torch.nn.Linear(2, 2)


class FakePipeline:
    def __init__(self, device="cpu"):
        self.device = device
        self.localizer = CLIPSegLocalizer(device=device)
        self.pipe = _Inner()

    def _preload_lora_deltas(self, m):
        return {}

    def set_lora_mode(self, m=None):
        pass

    def encode_prompt_cached(self, prompt, **kw):
        return ({"prompt": prompt}, {})

    def run_stage1_draft(self, prompt, seed=42, target_height=1024, target_width=1024, draft_factor=4, stage1_steps=14,
                         cached_prompts=None, step_callback=None, probe=None, **kw):
        t0 = time.perf_counter()
        s = target_height // (draft_factor or 2)
        low = _img(prompt, seed, s, sharp=0.2)
        if probe is not None:
            probe.step = 0
        return Stage1Output(draft_image_low=low, draft_image_upsampled=low.resize((target_width, target_height)),
                            latents_low=torch.zeros(1, (s // 16) ** 2, 128), stage1_time_s=time.perf_counter() - t0 + 0.01 * stage1_steps)

    def run_stage2_refinement(self, prompt, stage1, foveation_mask, full_res_foveation_mask=None, seed=42,
                              target_height=1024, target_width=1024, stage2_steps=14, **kw):
        img = stage1.draft_image_upsampled.copy()
        sharp = _img(prompt, seed, target_height, sharp=1.0)
        if full_res_foveation_mask is not None:
            m = Image.fromarray((full_res_foveation_mask.cpu().numpy() > 0.5).astype(np.uint8) * 255).resize(img.size)
            img.paste(sharp, (0, 0), m)
        else:
            img = sharp
        return img, 0.02 * stage2_steps

    def run_single_stage_full_hr(self, prompt, seed=42, target_height=1024, target_width=1024, num_steps=28, **kw):
        return _img(prompt, seed + 7, target_height), 0.04 * num_steps

    def run_single_pass(self, prompt, focus_prompts, seed=42, target_height=1024, target_width=1024, glance_steps=14,
                        switch_sigma=0.85, post_steps=14, mask_fn=None, probe=None, **kw):
        preview = _img(prompt, seed, target_height // 2, sharp=0.2)
        maps = probe.result() if probe is not None else None
        mask = mask_fn(preview, maps)
        st1 = Stage1Output(preview, preview.resize((target_width, target_height)), torch.zeros(1), 0.0)
        img, t = self.run_stage2_refinement(prompt, st1, mask.mask_token_grid, mask.mask_full_res, seed=seed,
                                            target_height=target_height, stage2_steps=post_steps)
        times = {"glance": 0.1, "mask": mask.inference_time_s, "promote": 0.01, "post": t}
        times["total"] = sum(times.values())
        return {"image": img, "preview": preview, "mask": mask, "times": times, "glance_steps_run": 4}

    def decode_fov(self, *a, **k):
        return _img("x", 0, 1024)
