"""Read where the DiT itself places each focus phrase: text-to-image attention maps, without changing outputs.

For every attention layer (double- and single-stream) we recompute queries/keys from the layer's inputs,
apply the same RoPE, take softmax(Q_img K^T / sqrt(d)) over all keys, and sum the probability mass that each
image token puts on the text tokens of a phrase (mean over heads). Result per step: [layers, phrases, h, w].

Only passes without a resolution mask are probed (Stage 1 / glance / full-HR); mixed-resolution passes are
skipped. Only the positive (prompt) CFG branch is recorded: `wrap()` marks the first model call of each step.

    probe = AttentionProbe(dit, token_groups, grid_hw=(32, 32))
    ... generation with model_fn wrapped by probe.wrap(model_fn, step) ...
    maps = probe.result()     # [steps, layers, phrases, h, w] float16
    probe.remove()
"""

import re
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from diffsynth.models.flux2_dit import _get_qkv_projections, apply_rotary_emb

from ..diffsynth_fov.dit import Flux2CRPAAttention, Flux2CRPAParallelSelfAttention

_STOP = {"a", "an", "the", "on", "in", "at", "of", "with", "to", "and", "near", "its", "is", "are", "by", "for", "from"}
# Focus words that do not occur in the prompt under the same stem.
_ALIASES = {"violinist": ["violin"], "vendor": ["vendor"]}


def phrase_token_groups(tokenizer, prompt: str, phrases: Sequence[str], max_length: int = 512) -> List[List[int]]:
    """Text-token indices (positions in the DiT's text sequence) of each phrase's content words in `prompt`.

    Reproduces the Qwen3 chat template used by Flux2FoveatedUnit_Qwen3PromptEmbedder, then matches content
    words of each phrase to words of the prompt (exact, or plural/singular variants) via character offsets.
    """
    text = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)
    enc = tokenizer(text, return_offsets_mapping=True, truncation=True, max_length=max_length)
    offsets = enc["offset_mapping"]
    p_start = text.find(prompt)
    assert p_start >= 0, "prompt not found inside chat template"
    prompt_words = [(m.start() + p_start, m.end() + p_start, m.group().lower()) for m in re.finditer(r"[A-Za-z]+", prompt)]

    def matches(fw: str, pw: str) -> bool:
        return pw == fw or pw in (fw + "s", fw + "es") or fw in (pw + "s", pw + "es") or pw in _ALIASES.get(fw, [])

    groups = []
    for phrase in phrases:
        words = [w for w in re.findall(r"[a-z]+", phrase.lower()) if w not in _STOP]
        spans = [(s, e) for (s, e, pw) in prompt_words if any(matches(fw, pw) for fw in words)]
        idx = [i for i, (a, b) in enumerate(offsets) if b > a and any(a < e and b > s for (s, e) in spans)]
        groups.append(idx)
    return groups


class AttentionProbe:
    def __init__(self, dit: torch.nn.Module, token_groups: List[List[int]], grid_hw: Tuple[int, int],
                 layer_filter: Optional[Callable[[int, str], bool]] = None):
        self.groups = [torch.tensor(g, dtype=torch.long) for g in token_groups]
        self.grid_hw = grid_hw
        self.enabled = False
        self.step = -1
        self.maps: Dict[int, List[torch.Tensor]] = {}
        self.layer_names: List[str] = []
        self._handles = []
        k = 0
        for name, mod in dit.named_modules():
            if isinstance(mod, (Flux2CRPAAttention, Flux2CRPAParallelSelfAttention)):
                if layer_filter is None or layer_filter(k, name):
                    self._handles.append(mod.register_forward_pre_hook(self._make_hook(), with_kwargs=True))
                    self.layer_names.append(name)
                k += 1

    def remove(self):
        for h in self._handles:
            h.remove()
        self._handles = []

    def wrap(self, model_fn: Callable, step: int) -> Callable:
        """Model fn that records only on the first call of this step (the positive CFG branch)."""
        calls = {"n": 0}

        def fn(**kwargs):
            self.enabled = calls["n"] == 0
            self.step = step
            calls["n"] += 1
            try:
                return model_fn(**kwargs)
            finally:
                self.enabled = False

        return fn

    def _make_hook(self):
        def hook(module, args, kwargs):
            if not self.enabled:
                return None
            rope = kwargs.get("image_rotary_emb")
            if rope is None or rope[2] is not None:  # mixed-resolution pass: not probed
                return None
            with torch.no_grad():
                if isinstance(module, Flux2CRPAAttention):
                    q, k, _, eq, ek, _ = _get_qkv_projections(module, kwargs["hidden_states"], kwargs["encoder_hidden_states"])
                    q = module.norm_q(q.unflatten(-1, (module.heads, -1)))
                    k = module.norm_k(k.unflatten(-1, (module.heads, -1)))
                    eq = module.norm_added_q(eq.unflatten(-1, (module.heads, -1)))
                    ek = module.norm_added_k(ek.unflatten(-1, (module.heads, -1)))
                    n_txt = eq.shape[1]
                    query, key = torch.cat([eq, q], dim=1), torch.cat([ek, k], dim=1)
                else:
                    hs = kwargs["hidden_states"]
                    w = module.to_qkv_mlp_proj.weight[: 3 * module.inner_dim]
                    b = module.to_qkv_mlp_proj.bias
                    qkv = torch.nn.functional.linear(hs, w, None if b is None else b[: 3 * module.inner_dim])
                    query, key, _ = qkv.chunk(3, dim=-1)
                    query = module.norm_q(query.unflatten(-1, (module.heads, -1)))
                    key = module.norm_k(key.unflatten(-1, (module.heads, -1)))
                    n_txt = hs.shape[1] - self.grid_hw[0] * self.grid_hw[1]
                query = apply_rotary_emb(query, rope[0], sequence_dim=1)
                key = apply_rotary_emb(key, rope[0], sequence_dim=1)
                q_img = query[:, n_txt:].float().transpose(1, 2)          # [B, H, S_img, D]
                kk = key.float().transpose(1, 2)                           # [B, H, S, D]
                probs = torch.softmax(q_img @ kk.transpose(-1, -2) / q_img.shape[-1] ** 0.5, dim=-1)
                h, w_ = self.grid_hw
                per_phrase = []
                for g in self.groups:
                    if len(g) == 0:
                        per_phrase.append(torch.zeros(h, w_, device=probs.device))
                    else:
                        per_phrase.append(probs[0, :, :, g.to(probs.device)].sum(-1).mean(0).view(h, w_))
                self.maps.setdefault(self.step, []).append(torch.stack(per_phrase).half().cpu())
            return None

        return hook

    def result(self) -> np.ndarray:
        """[steps, layers, phrases, h, w] float16 (steps in recorded order)."""
        steps = sorted(self.maps)
        if not steps:
            return np.zeros((0, len(self.layer_names), len(self.groups)) + tuple(self.grid_hw), dtype=np.float16)
        return torch.stack([torch.stack(self.maps[s]) for s in steps]).numpy()

    def reset(self):
        self.maps = {}


def probe_heatmaps(maps: np.ndarray, steps: Optional[Sequence[int]] = None,
                   layers: Optional[Sequence[int]] = None) -> np.ndarray:
    """Average probe maps over chosen steps/layers -> [phrases, h, w] float32, each min-max normalized."""
    m = maps.astype(np.float32)
    if m.ndim != 5 or m.shape[0] == 0 or m.shape[1] == 0:  # nothing recorded
        return np.zeros(m.shape[2:] if m.ndim == 5 else (0, 1, 1), dtype=np.float32)
    if steps is not None:
        m = m[list(steps)]
    if layers is not None:
        m = m[:, list(layers)]
    m = m.mean(axis=(0, 1))
    lo = m.min(axis=(1, 2), keepdims=True)
    hi = m.max(axis=(1, 2), keepdims=True)
    return (m - lo) / np.maximum(hi - lo, 1e-6)
