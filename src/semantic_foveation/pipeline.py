"""Two-Stage Semantic Foveated Diffusion Pipeline.

Implements the full method described in method.tex:
  - Stage 1: Coarse low-resolution draft generation on an (h/2 x w/2) token grid
             + open-vocabulary semantic mask inference via CLIPSeg.
  - Stage 2: Selective high-resolution re-encoding of masked blocks, merging with
             Stage-1 peripheral low-resolution latents, partial flow-matching
             re-noising at t_switch, mixed-resolution denoising with CRPA RoPE
             attention and Foveated LoRA, and Gaussian-smoothed pixel-space blending.
"""

from dataclasses import dataclass
import math
import os
import time
from typing import Callable, Dict, List, Optional, Tuple, Union

from einops import rearrange
from huggingface_hub import hf_hub_download
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from diffsynth.core import ModelConfig, load_state_dict
from diffsynth.diffusion.flow_match import FlowMatchScheduler
from diffsynth.pipelines.flux2_image import Flux2ImagePipeline

from ..diffsynth_fov.pipeline import Flux2FoveatedImagePipeline, _gaussian_blur_mask_2d
from ..masks.shapes import create_foveation_mask, create_foveation_mask_full_res
from .localizer import CLIPSegLocalizer, SemanticMaskOutput


HF_LORA_REPO = "bchao1/foveated-diffusion"
IMAGE_LORA_FILES = {
    "random": "image/fov_random.safetensors",
    "bbox": "image/fov_bbox.safetensors",
    "saliency": "image/fov_saliency.safetensors",
    "no_fov": "image/no_fov.safetensors",
}


@dataclass
class Stage1Output:
    """Outputs from Stage 1 low-resolution draft generation."""
    draft_image_low: Image.Image       # Coarse RGB draft at (H/2, W/2)
    draft_image_upsampled: Image.Image # Bicubically upsampled RGB draft at (H, W)
    latents_low: torch.Tensor          # Clean LR latents z_0^low of shape [1, (h/2)*(w/2), C]
    stage1_time_s: float               # Wall-clock latency for Stage 1 denoising + decode


@dataclass
class SemanticFoveatedOutput:
    """Full output of the 2-stage Semantic Foveated Diffusion pipeline."""
    image: Image.Image                 # Final blended H x W RGB image
    stage1: Stage1Output               # Stage 1 draft outputs
    mask_output: SemanticMaskOutput    # CLIPSeg heatmap and block-aligned mask M
    stage2_time_s: float               # Wall-clock latency for Stage 2 re-encode + denoise + decode
    total_time_s: float                # End-to-end latency (Stage 1 + Mask Inference + Stage 2)


def set_flux2_subtrajectory_timesteps(
    scheduler: FlowMatchScheduler,
    num_inference_steps: int,
    t_switch: float = 1.0,
    dynamic_shift_len: int = 4096,
):
    """Configure FLUX.2 flow-matching schedule so sigmas[0] equals the exact noise level t_switch.

    Upstream `set_timesteps_flux2` applies the exponential time-shift exp(mu)/(exp(mu) + (1/u - 1))
    after linearly scaling `denoising_strength`, which warps `denoising_strength=0.5` into
    `sigmas[0] ~= 0.90`. Here we invert the FLUX.2 shift at `t_switch` so that:
      z_{t_switch} = (1 - t_switch) * z_0 + t_switch * z_1
    starts at the exact requested noise fraction `sigmas[0] = t_switch`.
    """
    sigma_min_shifted = 1.0 / max(20, num_inference_steps)
    mu = FlowMatchScheduler.compute_empirical_mu(dynamic_shift_len, max(20, num_inference_steps))
    exp_mu = math.exp(mu)

    if t_switch >= 0.999:
        u_start = 1.0
    else:
        t_clamped = max(sigma_min_shifted + 1e-4, min(0.999, float(t_switch)))
        # Invert sigma = exp_mu / (exp_mu + (1/u - 1))
        u_start = 1.0 / (1.0 + exp_mu * (1.0 / t_clamped - 1.0))

    u_min = 1.0 / (1.0 + exp_mu * (1.0 / sigma_min_shifted - 1.0))
    u = torch.linspace(u_start, u_min, num_inference_steps, dtype=torch.float32)
    sigmas = exp_mu / (exp_mu + (1.0 / u - 1.0))
    if t_switch < 0.999:
        sigmas[0] = float(t_switch)
    timesteps = sigmas * scheduler.num_train_timesteps
    scheduler.sigmas = sigmas
    scheduler.timesteps = timesteps
    scheduler.training = False


# Without it, refining an upsampled draft keeps the draft's blur (the model treats it as a soft photo).
DEFAULT_NEGATIVE_PROMPT = "blurry, out of focus, low resolution, soft, smooth, jpeg artifacts, upscaled"


class SemanticFoveatedPipeline:
    """End-to-end Semantic Foveated Diffusion pipeline & baseline runner."""

    def __init__(
        self,
        model_id: str = "black-forest-labs/FLUX.2-klein-base-4B",
        clipseg_model_id: str = "CIDAS/clipseg-rd64-refined",
        device: str = "cuda:0",
        torch_dtype: torch.dtype = torch.bfloat16,
        offload_text_encoder: bool = True,
        low_vram: bool = False,
        components: Tuple[str, ...] = ("transformer", "text_encoder", "vae"),
        load_localizer: bool = True,
        trim_text_padding: bool = False,
        stream_dit_resident_gb: Optional[float] = None,
    ):
        """`components` selects which FLUX.2 weights to load. On a machine with little RAM, load the
        text encoder and the DiT in separate processes (encode prompts first, cache them, then generate).

        `stream_dit_resident_gb`: for GPUs smaller than the DiT (e.g. 8 GB laptops). Keeps this many GB of
        DiT blocks on the GPU and streams the rest from CPU RAM at every forward; the text encoder then runs
        on the CPU. Outputs are unchanged; latencies are not comparable to a GPU that holds the whole model."""
        self.device = device
        self.low_vram = low_vram
        self.stream_dit = stream_dit_resident_gb is not None
        self._nega_cache: Dict[Tuple[str, Optional[int]], dict] = {}
        self.trim_text_padding = trim_text_padding
        self.last_text_lens: Tuple[int, int] = (0, 0)  # (prompt, negative prompt) tokens seen by the DiT
        self.torch_dtype = torch_dtype
        self.model_id = model_id
        self.offload_text_encoder = offload_text_encoder

        print(f"[SemanticFoveatedPipeline] Loading FLUX.2 Foveated Pipeline {components} on {device}...")
        file_patterns = {
            "transformer": "transformer/*.safetensors",
            "text_encoder": "text_encoder/*.safetensors",
            "vae": "vae/diffusion_pytorch_model.safetensors",
        }
        self.pipe = Flux2FoveatedImagePipeline.from_pretrained(
            torch_dtype=torch_dtype,
            device="cpu",
            model_configs=[
                ModelConfig(model_id=model_id, origin_file_pattern=file_patterns[name])
                for name in ("transformer", "text_encoder", "vae") if name in components
            ],
            tokenizer_config=ModelConfig(model_id=model_id, origin_file_pattern="tokenizer/"),
        )
        self.pipe.device = device
        if self.pipe.dit is not None:
            if self.stream_dit:
                self._setup_dit_streaming(stream_dit_resident_gb)
            else:
                self.pipe.dit.to(device)
        if self.pipe.vae is not None:
            self.pipe.vae.to(device)

        self.localizer = None
        if load_localizer:
            print(f"[SemanticFoveatedPipeline] Loading CLIPSeg localizer ({clipseg_model_id}) on {device}...")
            self.localizer = CLIPSegLocalizer(model_id=clipseg_model_id, device=device)

        # Cache of precomputed LoRA weight deltas {mode: {layer_name: delta_tensor_cpu}}
        self._lora_deltas: Dict[str, Dict[str, torch.Tensor]] = {}
        self._active_lora_mode: Optional[str] = None
        self._dit_modules: Dict[str, torch.nn.Module] = (
            dict(self.pipe.dit.named_modules()) if self.pipe.dit is not None else {}
        )

    def _setup_dit_streaming(self, resident_gb: float):
        """Put the DiT's small modules and the first `resident_gb` GB of blocks on the GPU; stream the others.

        A streamed block keeps its CPU tensors as the master copy: a pre-forward hook copies them to the GPU
        and a post-forward hook points the parameters back at the CPU masters (no copy back). LoRA switches
        edit the masters in place, so they persist.
        """
        dit = self.pipe.dit
        block_lists = ("transformer_blocks", "single_transformer_blocks")
        for name, child in dit.named_children():
            if name not in block_lists:
                child.to(self.device)
        budget, used, n_streamed = resident_gb * 1024 ** 3, 0, 0
        blocks = list(dit.transformer_blocks) + list(dit.single_transformer_blocks)
        for block in blocks:
            nbytes = sum(p.numel() * p.element_size() for p in block.parameters())
            if used + nbytes <= budget:
                block.to(self.device)
                used += nbytes
                continue
            n_streamed += 1
            for mod in block.modules():
                for k, buf in mod._buffers.items():
                    if buf is not None:
                        mod._buffers[k] = buf.to(self.device)
            params = list(block.parameters())
            masters = [p.data for p in params]

            def pre_hook(_mod, _args, params=params, masters=masters):
                for p, m in zip(params, masters):
                    p.data = m.to(self.device, non_blocking=True)

            def post_hook(_mod, _args, _out, params=params, masters=masters):
                for p, m in zip(params, masters):
                    p.data = m

            block.register_forward_pre_hook(pre_hook)
            block.register_forward_hook(post_hook)
        print(f"[SemanticFoveatedPipeline] DiT streaming: {len(blocks) - n_streamed}/{len(blocks)} blocks resident "
              f"({used / 1024 ** 3:.1f} GB), {n_streamed} streamed from CPU")

    def _preload_lora_deltas(self, lora_mode: str) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
        """Load the low-rank LoRA factors (B, A) onto the GPU for fast LoRA switching.

        Only the small factors are cached; the dense delta B @ A is recomputed on the GPU at switch time
        (outside every timed region). Caching dense deltas costs about a full DiT (~8 GB) of RAM per mode.
        """
        if lora_mode in self._lora_deltas:
            return self._lora_deltas[lora_mode]

        if os.path.exists(lora_mode):
            lora_path = lora_mode
        else:
            assert lora_mode in IMAGE_LORA_FILES, f"Unknown lora_mode: {lora_mode}"
            lora_path = hf_hub_download(repo_id=HF_LORA_REPO, filename=IMAGE_LORA_FILES[lora_mode])

        raw_sd = load_state_dict(lora_path, torch_dtype=self.torch_dtype, device="cpu")
        lora_loader = self.pipe.lora_loader(torch_dtype=self.torch_dtype, device=self.device)
        converted = lora_loader.convert_state_dict(raw_sd)
        layer_names = sorted(
            set(k.replace(".lora_B.weight", "") for k in converted if k.endswith(".lora_B.weight"))
        )

        factors: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        for name in layer_names:
            if name not in self._dit_modules:
                continue
            factors[name] = (
                converted[name + ".lora_B.weight"].to(device=self.device),
                converted[name + ".lora_A.weight"].to(device=self.device),
            )

        self._lora_deltas[lora_mode] = factors
        return factors

    def _lora_delta(self, w_up: torch.Tensor, w_down: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
        """Dense delta B @ A, computed in fp32 and cast to the weight's dtype (same arithmetic as before)."""
        w_up = w_up.to(device=like.device, dtype=torch.float32)
        w_down = w_down.to(device=like.device, dtype=torch.float32)
        if w_up.ndim == 4:
            delta = torch.mm(w_up.squeeze(3).squeeze(2), w_down.squeeze(3).squeeze(2)).unsqueeze(2).unsqueeze(3)
        else:
            delta = torch.mm(w_up, w_down)
        return delta.to(dtype=self.torch_dtype).to(dtype=like.dtype)

    @torch.no_grad()
    def set_lora_mode(self, lora_mode: Optional[str] = None):
        """Switch the DiT between base weights (`None`) and a Foveated LoRA (`"random"`, `"bbox"`, `"saliency"`)."""
        if lora_mode == self._active_lora_mode:
            return

        # 1. Subtract currently active LoRA if any
        if self._active_lora_mode is not None:
            old_factors = self._lora_deltas[self._active_lora_mode]
            for name, (w_up, w_down) in old_factors.items():
                mod = self._dit_modules[name]
                mod.weight.data.sub_(self._lora_delta(w_up, w_down, mod.weight))
            self._active_lora_mode = None

        # 2. Add new LoRA if requested
        if lora_mode is not None and lora_mode != "none":
            new_factors = self._preload_lora_deltas(lora_mode)
            for name, (w_up, w_down) in new_factors.items():
                mod = self._dit_modules[name]
                mod.weight.data.add_(self._lora_delta(w_up, w_down, mod.weight))
            self._active_lora_mode = lora_mode

    @torch.no_grad()
    def encode_prompt_cached(
        self,
        prompt: str,
        negative_prompt: str = DEFAULT_NEGATIVE_PROMPT,
        cfg_scale: float = 4.0,
        trim_text_padding: Optional[bool] = None,
        text_pad_to: Optional[int] = None,
    ) -> Tuple[dict, dict]:
        """Encode positive and negative prompts once and optionally offload the text encoder to CPU.

        By default prompts are padded to 512 text tokens, which the DiT processes at every step.
        `trim_text_padding=True` keeps only the real prompt tokens; `text_pad_to=k` pads to k tokens
        instead of 512 (k=0 is the same as trimming). Both default to the pipeline's settings.
        """
        if text_pad_to is None:
            trim = self.trim_text_padding if trim_text_padding is None else trim_text_padding
            text_pad_to = 0 if trim else None
        inputs_posi = {"prompt": prompt}
        inputs_nega = {"negative_prompt": negative_prompt}

        for unit in self.pipe.units:
            if unit.__class__.__name__ in (
                "Flux2FoveatedUnit_PromptEmbedder",
                "Flux2FoveatedUnit_Qwen3PromptEmbedder",
            ):
                if hasattr(unit, "keep_tokens"):
                    unit.keep_tokens = text_pad_to
                if self.low_vram:
                    # DiT and text encoder do not fit on the GPU together; swap them (prompt encoding is untimed)
                    self.pipe.dit.to("cpu")
                    torch.cuda.empty_cache()
                if self.pipe.text_encoder_qwen3 is not None and not self.stream_dit:
                    enc_dev = next(self.pipe.text_encoder_qwen3.parameters()).device
                    if enc_dev != torch.device(self.device):
                        self.pipe.text_encoder_qwen3.to(self.device)
                inputs_posi = unit.process(self.pipe, prompt=prompt)
                if cfg_scale != 1.0:
                    if not self.stream_dit:
                        inputs_nega = unit.process(self.pipe, prompt=negative_prompt)
                    else:  # CPU encoding is slow: the negative prompt is the same for every scene
                        key = (negative_prompt, text_pad_to)
                        if key not in self._nega_cache:
                            self._nega_cache[key] = unit.process(self.pipe, prompt=negative_prompt)
                        inputs_nega = self._nega_cache[key]

        if self.stream_dit:
            pass  # text encoder stays on the CPU
        elif (self.offload_text_encoder or self.low_vram) and self.pipe.text_encoder_qwen3 is not None:
            self.pipe.text_encoder_qwen3.to("cpu")
            torch.cuda.empty_cache()
        if self.low_vram:
            self.pipe.dit.to(self.device)

        def _text_len(inputs: dict) -> int:
            emb = inputs.get("prompt_embeds")
            return int(emb.shape[1]) if emb is not None else 0

        self.last_text_lens = (_text_len(inputs_posi), _text_len(inputs_nega))
        if text_pad_to is not None and text_pad_to < 512 and self.last_text_lens[0] >= 512:
            # Only the Qwen3 embedder (FLUX.2-klein) supports this; fail loudly rather than mislabel results.
            raise NotImplementedError("text padding change had no effect: the active text embedder does not support it")
        return inputs_posi, inputs_nega

    @torch.no_grad()
    def run_stage1_draft(
        self,
        prompt: str,
        seed: int = 42,
        target_height: int = 1024,
        target_width: int = 1024,
        lr_factor: int = 2,
        stage1_steps: int = 14,
        cfg_scale: float = 4.0,
        embedded_guidance: float = 4.0,
        cached_prompts: Optional[Tuple[dict, dict]] = None,
        lora_mode: Optional[str] = "no_fov",
        draft_factor: Optional[int] = None,
        step_callback: Optional[Callable] = None,
        probe=None,
    ) -> Stage1Output:
        """Stage 1: Generate a coarse low-resolution draft at (H/draft_factor, W/draft_factor).

        `step_callback(stage, step, sigma, latents, velocity)` is called after every model evaluation (for
        trajectory videos; it runs inside the timed region, so do not time runs that use it). `probe` is an
        AttentionProbe recording text-to-image attention on the positive CFG branch.
        """
        self.set_lora_mode(lora_mode)

        if cached_prompts is None:
            inputs_posi, inputs_nega = self.encode_prompt_cached(prompt, cfg_scale=cfg_scale)
        else:
            inputs_posi, inputs_nega = cached_prompts

        draft_factor = draft_factor or lr_factor
        draft_h = target_height // draft_factor
        draft_w = target_width // draft_factor
        latent_h = draft_h // 16
        latent_w = draft_w // 16

        torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()

        set_flux2_subtrajectory_timesteps(
            self.pipe.scheduler,
            num_inference_steps=stage1_steps,
            t_switch=1.0,
            dynamic_shift_len=latent_h * latent_w,
        )

        # Generate low-res noise matching the (h/2, w/2) token grid
        noise_low = self.pipe.generate_noise(
            (1, 128, latent_h, latent_w),
            seed=seed,
            rand_device=self.device,
            rand_torch_dtype=self.torch_dtype,
        )
        latents = noise_low.reshape(1, 128, latent_h * latent_w).permute(0, 2, 1)

        latent_ids, _, _ = self.pipe._prepare_latent_image_ids_foveation(
            batch_size=1,
            height=latent_h,
            width=latent_w,
            device=self.device,
            dtype=self.torch_dtype,
            foveation_mask=None,
            lr_factor=lr_factor,
        )
        if latent_ids.ndim == 2:
            latent_ids = latent_ids.unsqueeze(0)

        inputs_shared = {
            "cfg_scale": cfg_scale,
            "embedded_guidance": embedded_guidance,
            "height": draft_h,
            "width": draft_w,
            "latents": latents,
            "image_ids": latent_ids,
            "resolution_mask": None,
            "resolution_mask_top_left": None,
            "lr_downsample_factor": lr_factor,
        }

        models = {"dit": self.pipe.dit}
        for progress_id, timestep in enumerate(self.pipe.scheduler.timesteps):
            timestep_val = timestep.unsqueeze(0).to(dtype=self.torch_dtype, device=self.device)
            inputs_shared["latents"] = latents
            model_fn = probe.wrap(self.pipe.model_fn, progress_id) if probe is not None else self.pipe.model_fn
            noise_pred = self.pipe.cfg_guided_model_fn(
                model_fn,
                cfg_scale,
                inputs_shared,
                inputs_posi,
                inputs_nega,
                **models,
                timestep=timestep_val,
                progress_id=progress_id,
            )
            noise_pred = noise_pred[:, :latents.size(1), :]
            if step_callback is not None:
                step_callback("stage1", progress_id, float(self.pipe.scheduler.sigmas[progress_id]), latents, noise_pred)
            latents = self.pipe.step(
                self.pipe.scheduler,
                progress_id=progress_id,
                noise_pred=noise_pred,
                latents=latents,
            )

        # Decode coarse RGB draft image x_hat^low = D(z_hat_0^low)
        latents_spatial = rearrange(latents, "B (H W) C -> B C H W", H=latent_h, W=latent_w)
        decoded_low = self.pipe.vae.decode(latents_spatial)
        draft_image_low = self.pipe.vae_output_to_image(decoded_low)

        torch.cuda.synchronize(self.device)
        stage1_time_s = time.perf_counter() - t0

        draft_image_upsampled = draft_image_low.resize(
            (target_width, target_height), resample=Image.Resampling.BICUBIC
        )

        return Stage1Output(
            draft_image_low=draft_image_low,
            draft_image_upsampled=draft_image_upsampled,
            latents_low=latents.clone(),
            stage1_time_s=stage1_time_s,
        )

    @torch.no_grad()
    def run_stage2_refinement(
        self,
        prompt: str,
        stage1: Stage1Output,
        foveation_mask: Optional[torch.Tensor],
        full_res_foveation_mask: Optional[torch.Tensor] = None,
        seed: int = 42,
        target_height: int = 1024,
        target_width: int = 1024,
        lr_factor: int = 2,
        stage2_steps: int = 14,
        t_switch: float = 0.50,
        cfg_scale: float = 4.0,
        embedded_guidance: float = 4.0,
        lora_mode: Optional[str] = "random",
        soft_foveation_blend: bool = True,
        cached_prompts: Optional[Tuple[dict, dict]] = None,
        step_callback: Optional[Callable] = None,
    ) -> Tuple[Image.Image, float]:
        """Stage 2: Selective HR re-encoding, partial re-noising at t_switch, and mixed-res denoising.

        If `foveation_mask` is None (or all ones), refines all 4096 HR tokens (Stage-2 Full-HR Oracle).
        """
        self.set_lora_mode(lora_mode)

        if cached_prompts is None:
            inputs_posi, inputs_nega = self.encode_prompt_cached(prompt, cfg_scale=cfg_scale)
        else:
            inputs_posi, inputs_nega = cached_prompts

        latent_h = target_height // 16
        latent_w = target_width // 16

        torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()

        # 1. Selective Re-Encoding into Mixed-Resolution Tokens:
        #    Upsample x_hat^low to (H, W) and encode via VAE encoder: z_hat_0^high = E(Up(x_hat^low))
        upsampled_tensor = self.pipe.preprocess_image(stage1.draft_image_upsampled).to(
            device=self.device, dtype=self.torch_dtype
        )
        z0_high_spatial = self.pipe.vae.encode(upsampled_tensor)
        z0_high = rearrange(z0_high_spatial, "B C H W -> B (H W) C")
        low_h, low_w = latent_h // lr_factor, latent_w // lr_factor
        if stage1.latents_low.shape[1] == low_h * low_w:
            z0_low = stage1.latents_low.to(device=self.device, dtype=self.torch_dtype)
        else:
            # Draft grid differs from the periphery grid: re-encode the draft at periphery resolution
            draft_periph = stage1.draft_image_low.resize(
                (target_width // lr_factor, target_height // lr_factor), resample=Image.Resampling.BICUBIC
            )
            low_tensor = self.pipe.preprocess_image(draft_periph).to(device=self.device, dtype=self.torch_dtype)
            z0_low = rearrange(self.pipe.vae.encode(low_tensor), "B C H W -> B (H W) C")

        # Merge z0_high (inside M) and z0_low (outside M) into mixed-res sequence z_hat_0^fov
        z0_fov = self.pipe._downsample_latents(
            z0_high,
            latent_h,
            latent_w,
            foveation_mask=foveation_mask,
            latents_downsampled=z0_low,
            lr_factor=lr_factor,
        )

        # 2. Partial Re-Noising at t_switch:
        #    z_{t_switch}^fov = (1 - t_switch) * z_hat_0^fov + t_switch * z_1^fov
        set_flux2_subtrajectory_timesteps(
            self.pipe.scheduler,
            num_inference_steps=stage2_steps,
            t_switch=t_switch,
            dynamic_shift_len=latent_h * latent_w,
        )

        # Sample spatially aligned Gaussian noise z_1^fov
        noise_high = self.pipe.generate_noise(
            (1, 128, latent_h, latent_w),
            seed=seed + 1000,
            rand_device=self.device,
            rand_torch_dtype=self.torch_dtype,
        ).reshape(1, 128, latent_h * latent_w).permute(0, 2, 1)
        noise_low = self.pipe.generate_noise(
            (1, 128, latent_h // lr_factor, latent_w // lr_factor),
            seed=seed + 1000,
            rand_device=self.device,
            rand_torch_dtype=self.torch_dtype,
        ).reshape(1, 128, (latent_h // lr_factor) * (latent_w // lr_factor)).permute(0, 2, 1)

        z1_fov = self.pipe._downsample_latents(
            noise_high,
            latent_h,
            latent_w,
            foveation_mask=foveation_mask,
            latents_downsampled=noise_low,
            lr_factor=lr_factor,
        )

        latents = self.pipe.scheduler.add_noise(
            z0_fov, z1_fov, timestep=self.pipe.scheduler.timesteps[0]
        )

        latents = self._denoise_mixed(
            latents, foveation_mask, inputs_posi, inputs_nega, target_height, target_width, lr_factor,
            cfg_scale, embedded_guidance, step_callback=step_callback,
        )
        image = self.decode_fov(latents, foveation_mask, full_res_foveation_mask, target_height, target_width,
                                lr_factor, soft_foveation_blend)

        torch.cuda.synchronize(self.device)
        stage2_time_s = time.perf_counter() - t0
        return image, stage2_time_s

    def _denoise_mixed(
        self,
        latents: torch.Tensor,
        foveation_mask: Optional[torch.Tensor],
        inputs_posi: dict,
        inputs_nega: dict,
        target_height: int,
        target_width: int,
        lr_factor: int,
        cfg_scale: float,
        embedded_guidance: float,
        step_callback: Optional[Callable] = None,
    ) -> torch.Tensor:
        """Run the scheduler's current timesteps on a mixed-resolution (or full-HR if mask is None) sequence."""
        latent_h = target_height // 16
        latent_w = target_width // 16
        # Prepare CRPA RoPE coordinates and resolution masks once before the loop
        latent_ids, resolution_mask, resolution_mask_top_left = (
            self.pipe._prepare_latent_image_ids_foveation(
                batch_size=1,
                height=latent_h,
                width=latent_w,
                device=self.device,
                dtype=self.torch_dtype,
                foveation_mask=foveation_mask,
                lr_factor=lr_factor,
            )
        )
        if latent_ids.ndim == 2:
            latent_ids = latent_ids.unsqueeze(0)

        inputs_shared = {
            "cfg_scale": cfg_scale,
            "embedded_guidance": embedded_guidance,
            "height": target_height,
            "width": target_width,
            "latents": latents,
            "image_ids": latent_ids,
            "resolution_mask": resolution_mask,
            "resolution_mask_top_left": resolution_mask_top_left,
            "lr_downsample_factor": lr_factor,
        }

        models = {"dit": self.pipe.dit}
        for progress_id, timestep in enumerate(self.pipe.scheduler.timesteps):
            timestep_val = timestep.unsqueeze(0).to(dtype=self.torch_dtype, device=self.device)
            inputs_shared["latents"] = latents
            noise_pred = self.pipe.cfg_guided_model_fn(
                self.pipe.model_fn,
                cfg_scale,
                inputs_shared,
                inputs_posi,
                inputs_nega,
                **models,
                timestep=timestep_val,
                progress_id=progress_id,
            )
            if foveation_mask is None:
                noise_pred = noise_pred[:, :latents.size(1), :]
            if step_callback is not None:
                step_callback("stage2", progress_id, float(self.pipe.scheduler.sigmas[progress_id]), latents, noise_pred)
            latents = self.pipe.step(
                self.pipe.scheduler,
                progress_id=progress_id,
                noise_pred=noise_pred,
                latents=latents,
            )
        return latents

    @torch.no_grad()
    def decode_fov(
        self,
        latents: torch.Tensor,
        foveation_mask: Optional[torch.Tensor],
        full_res_foveation_mask: Optional[torch.Tensor],
        target_height: int,
        target_width: int,
        lr_factor: int = 2,
        soft_foveation_blend: bool = True,
    ) -> Image.Image:
        """Decode a mixed-resolution (or full-HR) token sequence to an image (also used for x0 previews)."""
        latent_h = target_height // 16
        latent_w = target_width // 16
        # 3. Decode & Blend:
        #    Split z_0^fov into HR and LR grids, decode both with VAE D, and blend using smoothed mask M'
        if foveation_mask is not None:
            low_res_latents = self.pipe._downsample_remaining_high_res(
                latents, latent_h, latent_w, foveation_mask=foveation_mask, lr_factor=lr_factor
            )
            h_d, w_d = latent_h // lr_factor, latent_w // lr_factor
            low_res_spatial = low_res_latents.view(1, h_d, w_d, -1).permute(0, 3, 1, 2)
            low_res_image = self.pipe.vae.decode(low_res_spatial)

            high_res_latents = self.pipe._upsample_latents(
                latents, latent_h, latent_w, foveation_mask=foveation_mask, lr_factor=lr_factor
            )
            high_res_spatial = high_res_latents.view(1, latent_h, latent_w, -1).permute(0, 3, 1, 2)
            high_res_image = self.pipe.vae.decode(high_res_spatial)

            low_res_image = F.interpolate(
                low_res_image, size=(target_height, target_width), mode="bicubic", align_corners=False
            )

            if full_res_foveation_mask is not None:
                hr_mask = full_res_foveation_mask[None, None, :, :].float()
            else:
                hr_mask = F.interpolate(
                    foveation_mask[None, None, :, :].float(),
                    size=(target_height, target_width),
                    mode="nearest",
                )
            hr_mask = hr_mask.to(device=self.device, dtype=latents.dtype)

            if soft_foveation_blend:
                upscale = target_height / latent_h
                hr_mask = _gaussian_blur_mask_2d(
                    hr_mask, sigma_pixels=upscale, device=self.device, dtype=latents.dtype
                ).clamp(0.0, 1.0)

            merged = low_res_image * (1.0 - hr_mask) + high_res_image * hr_mask
            image = self.pipe.vae_output_to_image(merged)
        else:
            latents_spatial = rearrange(latents, "B (H W) C -> B C H W", H=latent_h, W=latent_w)
            decoded = self.pipe.vae.decode(latents_spatial)
            image = self.pipe.vae_output_to_image(decoded)
        return image

    @torch.no_grad()
    def run_single_stage_full_hr(
        self,
        prompt: str,
        seed: int = 42,
        target_height: int = 1024,
        target_width: int = 1024,
        num_steps: int = 28,
        cfg_scale: float = 4.0,
        embedded_guidance: float = 4.0,
        cached_prompts: Optional[Tuple[dict, dict]] = None,
        lora_mode: Optional[str] = "no_fov",
        step_callback: Optional[Callable] = None,
    ) -> Tuple[Image.Image, float]:
        """Baseline: Standard single-stage full-resolution (1024x1024, 4096 tokens) generation."""
        self.set_lora_mode(lora_mode)
        if cached_prompts is None:
            inputs_posi, inputs_nega = self.encode_prompt_cached(prompt, cfg_scale=cfg_scale)
        else:
            inputs_posi, inputs_nega = cached_prompts

        latent_h = target_height // 16
        latent_w = target_width // 16

        torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()

        set_flux2_subtrajectory_timesteps(
            self.pipe.scheduler,
            num_inference_steps=num_steps,
            t_switch=1.0,
            dynamic_shift_len=latent_h * latent_w,
        )

        noise = self.pipe.generate_noise(
            (1, 128, latent_h, latent_w),
            seed=seed,
            rand_device=self.device,
            rand_torch_dtype=self.torch_dtype,
        )
        latents = noise.reshape(1, 128, latent_h * latent_w).permute(0, 2, 1)

        latent_ids, _, _ = self.pipe._prepare_latent_image_ids_foveation(
            batch_size=1,
            height=latent_h,
            width=latent_w,
            device=self.device,
            dtype=self.torch_dtype,
            foveation_mask=None,
            lr_factor=2,
        )
        if latent_ids.ndim == 2:
            latent_ids = latent_ids.unsqueeze(0)

        inputs_shared = {
            "cfg_scale": cfg_scale,
            "embedded_guidance": embedded_guidance,
            "height": target_height,
            "width": target_width,
            "latents": latents,
            "image_ids": latent_ids,
            "resolution_mask": None,
            "resolution_mask_top_left": None,
            "lr_downsample_factor": 2,
        }

        models = {"dit": self.pipe.dit}
        for progress_id, timestep in enumerate(self.pipe.scheduler.timesteps):
            timestep_val = timestep.unsqueeze(0).to(dtype=self.torch_dtype, device=self.device)
            inputs_shared["latents"] = latents
            noise_pred = self.pipe.cfg_guided_model_fn(
                self.pipe.model_fn,
                cfg_scale,
                inputs_shared,
                inputs_posi,
                inputs_nega,
                **models,
                timestep=timestep_val,
                progress_id=progress_id,
            )
            noise_pred = noise_pred[:, :latents.size(1), :]
            if step_callback is not None:
                step_callback("full_hr", progress_id, float(self.pipe.scheduler.sigmas[progress_id]), latents, noise_pred)
            latents = self.pipe.step(
                self.pipe.scheduler,
                progress_id=progress_id,
                noise_pred=noise_pred,
                latents=latents,
            )

        latents_spatial = rearrange(latents, "B (H W) C -> B C H W", H=latent_h, W=latent_w)
        decoded = self.pipe.vae.decode(latents_spatial)
        image = self.pipe.vae_output_to_image(decoded)

        torch.cuda.synchronize(self.device)
        elapsed_s = time.perf_counter() - t0
        return image, elapsed_s

    @torch.no_grad()
    def run_single_pass(
        self,
        prompt: str,
        focus_prompts: Union[str, List[str]],
        seed: int = 42,
        target_height: int = 1024,
        target_width: int = 1024,
        lr_factor: int = 2,
        glance_steps: int = 14,
        switch_sigma: float = 0.85,
        post_steps: int = 14,
        cfg_scale: float = 4.0,
        embedded_guidance: float = 4.0,
        lora_mode: str = "random",
        cached_prompts: Optional[Tuple[dict, dict]] = None,
        mask_fn: Optional[Callable] = None,
        probe=None,
        step_callback: Optional[Callable] = None,
        soft_foveation_blend: bool = True,
    ) -> Dict:
        """Idea 3B, "look then focus": one trajectory, no separate draft.

        1. Glance: denoise the whole image on the periphery grid (target / lr_factor, e.g. 512^2 for a 1024^2
           target) with the base LoRA, following a `glance_steps` FLUX.2 schedule, and stop exactly at
           sigma = `switch_sigma` (the last step is shortened to land on it).
        2. Look: decode the model's current clean-image estimate x0 = x_t - sigma * v and localize the
           focus phrases on it (`mask_fn(preview_image, probe_maps) -> SemanticMaskOutput`).
        3. Focus: the periphery tokens keep their noisy glance state (nothing is re-noised or regenerated);
           inside the mask, the preview is upsampled, VAE-encoded at full resolution and noised to `switch_sigma`.
        4. Finish with `post_steps` mixed-resolution steps from `switch_sigma` to 0 with the foveated LoRA.

        Returns dict(image, preview, mask, times={glance, mask, promote, post, total}, glance_steps_run).
        """
        assert mask_fn is not None, "mask_fn(preview_image, probe_maps) is required"
        if cached_prompts is None:
            inputs_posi, inputs_nega = self.encode_prompt_cached(prompt, cfg_scale=cfg_scale)
        else:
            inputs_posi, inputs_nega = cached_prompts
        latent_h, latent_w = target_height // 16, target_width // 16
        low_h, low_w = latent_h // lr_factor, latent_w // lr_factor
        times = {}

        self.set_lora_mode("no_fov")
        torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()

        # ---- 1. glance on the periphery grid ----
        set_flux2_subtrajectory_timesteps(self.pipe.scheduler, num_inference_steps=glance_steps, t_switch=1.0,
                                          dynamic_shift_len=low_h * low_w)
        full_sigmas = [float(s) for s in self.pipe.scheduler.sigmas]
        n_run = next((i for i, s in enumerate(full_sigmas) if s <= switch_sigma), len(full_sigmas))
        n_run = max(1, n_run)
        sigmas = full_sigmas[:n_run] + [switch_sigma]        # Euler from sigmas[i] to sigmas[i+1]

        noise_low = self.pipe.generate_noise((1, 128, low_h, low_w), seed=seed, rand_device=self.device,
                                             rand_torch_dtype=self.torch_dtype)
        latents = noise_low.reshape(1, 128, low_h * low_w).permute(0, 2, 1)
        ids_low, _, _ = self.pipe._prepare_latent_image_ids_foveation(
            batch_size=1, height=low_h, width=low_w, device=self.device, dtype=self.torch_dtype,
            foveation_mask=None, lr_factor=lr_factor)
        if ids_low.ndim == 2:
            ids_low = ids_low.unsqueeze(0)
        inputs_shared = {"cfg_scale": cfg_scale, "embedded_guidance": embedded_guidance,
                         "height": target_height // lr_factor, "width": target_width // lr_factor,
                         "latents": latents, "image_ids": ids_low, "resolution_mask": None,
                         "resolution_mask_top_left": None, "lr_downsample_factor": lr_factor}
        x0_hat = None
        for i in range(n_run):
            sigma, sigma_next = sigmas[i], sigmas[i + 1]
            timestep_val = torch.tensor([sigma * self.pipe.scheduler.num_train_timesteps],
                                        dtype=self.torch_dtype, device=self.device)
            inputs_shared["latents"] = latents
            model_fn = probe.wrap(self.pipe.model_fn, i) if probe is not None else self.pipe.model_fn
            v = self.pipe.cfg_guided_model_fn(model_fn, cfg_scale, inputs_shared, inputs_posi, inputs_nega,
                                              dit=self.pipe.dit, timestep=timestep_val, progress_id=i)
            v = v[:, :latents.size(1), :]
            if step_callback is not None:
                step_callback("glance", i, sigma, latents, v)
            x0_hat = latents - sigma * v
            latents = latents + v * (sigma_next - sigma)
        glance_latents = latents  # noisy periphery state at exactly switch_sigma
        preview_spatial = rearrange(x0_hat, "B (H W) C -> B C H W", H=low_h, W=low_w)
        preview = self.pipe.vae_output_to_image(self.pipe.vae.decode(preview_spatial))
        torch.cuda.synchronize(self.device)
        times["glance"] = time.perf_counter() - t0

        # ---- 2. look ----
        t1 = time.perf_counter()
        probe_maps = probe.result() if probe is not None else None
        mask = mask_fn(preview, probe_maps)
        torch.cuda.synchronize(self.device)
        times["mask"] = time.perf_counter() - t1

        # ---- 3. focus: promote the masked region to full resolution ----
        t2 = time.perf_counter()
        self.set_lora_mode(lora_mode)  # weight edit; excluded from the timing below
        t2b = time.perf_counter()
        fov = mask.mask_token_grid
        up = preview.resize((target_width, target_height), resample=Image.Resampling.BICUBIC)
        z0_high = rearrange(self.pipe.vae.encode(self.pipe.preprocess_image(up).to(device=self.device, dtype=self.torch_dtype)),
                            "B C H W -> B (H W) C")
        noise_high = self.pipe.generate_noise((1, 128, latent_h, latent_w), seed=seed + 1000, rand_device=self.device,
                                              rand_torch_dtype=self.torch_dtype).reshape(1, 128, latent_h * latent_w).permute(0, 2, 1)
        hr_noisy = (1.0 - switch_sigma) * z0_high + switch_sigma * noise_high
        latents = self.pipe._downsample_latents(hr_noisy, latent_h, latent_w, foveation_mask=fov,
                                                latents_downsampled=glance_latents, lr_factor=lr_factor)
        torch.cuda.synchronize(self.device)
        times["promote"] = time.perf_counter() - t2b

        # ---- 4. finish the trajectory in mixed resolution ----
        t3 = time.perf_counter()
        set_flux2_subtrajectory_timesteps(self.pipe.scheduler, num_inference_steps=post_steps, t_switch=switch_sigma,
                                          dynamic_shift_len=latent_h * latent_w)
        latents = self._denoise_mixed(latents, fov, inputs_posi, inputs_nega, target_height, target_width, lr_factor,
                                      cfg_scale, embedded_guidance, step_callback=step_callback)
        image = self.decode_fov(latents, fov, mask.mask_full_res, target_height, target_width, lr_factor,
                                soft_foveation_blend)
        torch.cuda.synchronize(self.device)
        times["post"] = time.perf_counter() - t3
        times["total"] = times["glance"] + times["mask"] + times["promote"] + times["post"]
        return {"image": image, "preview": preview, "mask": mask, "times": times, "glance_steps_run": n_run}

    @torch.no_grad()
    def __call__(
        self,
        prompt: str,
        focus_prompt: Union[str, List[str]],
        seed: int = 42,
        target_height: int = 1024,
        target_width: int = 1024,
        lr_factor: int = 2,
        draft_factor: int = 4,
        stage1_steps: int = 14,
        stage2_steps: int = 14,
        t_switch: float = 0.85,
        budget_ratio: float = 0.25,
        selection_mode: str = "threshold",
        threshold: float = 0.5,
        dilation_blocks: int = 2,
        lora_mode: str = "random",
        soft_foveation_blend: bool = True,
        cfg_scale: float = 4.0,
    ) -> SemanticFoveatedOutput:
        """Run full 2-stage Semantic Foveated Diffusion end-to-end."""
        cached_prompts = self.encode_prompt_cached(prompt, cfg_scale=cfg_scale)

        stage1 = self.run_stage1_draft(
            prompt=prompt,
            seed=seed,
            target_height=target_height,
            target_width=target_width,
            lr_factor=lr_factor,
            stage1_steps=stage1_steps,
            cfg_scale=cfg_scale,
            cached_prompts=cached_prompts,
            lora_mode="no_fov",
            draft_factor=draft_factor,
        )

        mask_output = self.localizer.infer_mask(
            draft_image=stage1.draft_image_low,
            focus_prompt=focus_prompt,
            target_height=target_height,
            target_width=target_width,
            lr_factor=lr_factor,
            budget_ratio=budget_ratio,
            selection_mode=selection_mode,
            threshold=threshold,
            dilation_blocks=dilation_blocks,
        )

        final_image, stage2_time_s = self.run_stage2_refinement(
            prompt=prompt,
            stage1=stage1,
            foveation_mask=mask_output.mask_token_grid,
            full_res_foveation_mask=mask_output.mask_full_res,
            seed=seed,
            target_height=target_height,
            target_width=target_width,
            lr_factor=lr_factor,
            stage2_steps=stage2_steps,
            t_switch=t_switch,
            cfg_scale=cfg_scale,
            lora_mode=lora_mode,
            soft_foveation_blend=soft_foveation_blend,
            cached_prompts=cached_prompts,
        )

        total_time_s = stage1.stage1_time_s + mask_output.inference_time_s + stage2_time_s
        return SemanticFoveatedOutput(
            image=final_image,
            stage1=stage1,
            mask_output=mask_output,
            stage2_time_s=stage2_time_s,
            total_time_s=total_time_s,
        )
