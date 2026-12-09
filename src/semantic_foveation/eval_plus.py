"""Evaluation suite v2: an independent detector, stronger no-reference IQA, a preference model, LPIPS, CIs.

Why a second detector: CLIPSeg chooses our high-res region, so judging the result with CLIPSeg boxes favours
our method. OWLv2 (a different model family) locates objects for evaluation only.

Components (each optional; a missing package or model disables that metric instead of crashing):
  Detector       OWLv2 open-vocabulary boxes + confidence per phrase
  IQA            pyiqa TOPIQ-NR and MUSIQ on crops (higher = better perceived quality)
  PickScorer     PickScore v1 prompt-image preference (higher = better)
  LPIPS          pyiqa LPIPS distance between two images (lower = more similar)
  CLIP metrics   the original SemanticEvaluator (CLIP score, CLIP-IQA, high-frequency energy)

    suite = EvalSuite(device="cuda:0")
    boxes = suite.detect(image, ["a red fox", "a bench"])          # per phrase: (boxes [N,4], scores [N])
    row   = suite.object_metrics(image, "a red fox", box)            # crop metrics
    row  |= suite.image_metrics(image, prompt)                       # whole-image metrics
"""

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from .metrics import SemanticEvaluator, high_freq_energy

Box = Tuple[int, int, int, int]


def square_box(box: Sequence[float], width: int, height: int, pad: float = 0.3, min_side: int = 160) -> Box:
    """Square crop box around `box` (x0, y0, x1, y1), padded, at least `min_side`, clipped to the image."""
    x0, y0, x1, y1 = [float(v) for v in box]
    side = int(min(width, height, max(min_side, (1 + pad) * max(x1 - x0, y1 - y0))))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    bx = int(np.clip(cx - side / 2, 0, width - side))
    by = int(np.clip(cy - side / 2, 0, height - side))
    return bx, by, bx + side, by + side


def box_mask(boxes: np.ndarray, grid_h: int, grid_w: int, img_h: int, img_w: int) -> np.ndarray:
    """Union of pixel boxes rasterized onto a (grid_h, grid_w) block grid: a block counts if its centre is inside."""
    ys = (np.arange(grid_h) + 0.5) * img_h / grid_h
    xs = (np.arange(grid_w) + 0.5) * img_w / grid_w
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    out = np.zeros((grid_h, grid_w), dtype=bool)
    for x0, y0, x1, y1 in np.asarray(boxes).reshape(-1, 4):
        out |= (xx >= x0) & (xx <= x1) & (yy >= y0) & (yy <= y1)
    return out


def bootstrap_ci(values: Sequence[float], n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> Tuple[float, float, float]:
    """(mean, low, high) percentile bootstrap CI of the mean, ignoring NaNs."""
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], dtype=np.float64)
    if v.size == 0:
        return float("nan"), float("nan"), float("nan")
    if v.size == 1:
        return float(v[0]), float(v[0]), float(v[0])
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, v.size, size=(n_boot, v.size))].mean(axis=1)
    return float(v.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_bootstrap_ci(a: Sequence[float], b: Sequence[float], **kw) -> Tuple[float, float, float]:
    """CI of mean(a - b) over pairs where both are finite (same scenes/objects)."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    ok = np.isfinite(a) & np.isfinite(b)
    return bootstrap_ci((a - b)[ok], **kw)


class Detector:
    """OWLv2 open-vocabulary detector (evaluation only)."""

    def __init__(self, model_id: str = "google/owlv2-base-patch16-ensemble", device: str = "cuda:0"):
        from transformers import Owlv2ForObjectDetection, Owlv2Processor

        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.processor = Owlv2Processor.from_pretrained(model_id)
        self.model = Owlv2ForObjectDetection.from_pretrained(model_id).to(self.device).eval()

    @torch.no_grad()
    def detect(self, image: Image.Image, phrases: List[str], top_k: int = 10) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Per phrase: (boxes [N, 4] in pixels xyxy, scores [N]) sorted by score, N <= top_k.

        OWLv2 pads the image to a square at the bottom/right; boxes are normalized to that padded square,
        so they are scaled by max(W, H). Decoded by hand to avoid version-specific post-processing APIs.
        """
        image = image.convert("RGB")
        w, h = image.size
        inputs = self.processor(text=[list(phrases)], images=image, return_tensors="pt").to(self.device)
        out = self.model(**inputs)
        logits = out.logits[0].float().sigmoid()                # [patches, n_phrases]
        boxes = out.pred_boxes[0].float()                       # [patches, 4] cx, cy, w, h in [0, 1]
        side = float(max(w, h))
        xyxy = torch.stack([(boxes[:, 0] - boxes[:, 2] / 2), (boxes[:, 1] - boxes[:, 3] / 2),
                            (boxes[:, 0] + boxes[:, 2] / 2), (boxes[:, 1] + boxes[:, 3] / 2)], dim=-1) * side
        xyxy[:, 0::2] = xyxy[:, 0::2].clamp(0, w)
        xyxy[:, 1::2] = xyxy[:, 1::2].clamp(0, h)
        results = []
        for k in range(len(phrases)):
            scores = logits[:, k]
            order = torch.argsort(scores, descending=True)
            keep: List[int] = []
            for i in order.tolist():  # greedy NMS at IoU 0.5
                if len(keep) >= top_k:
                    break
                if all(_iou(xyxy[i], xyxy[j]) < 0.5 for j in keep):
                    keep.append(i)
            results.append((xyxy[keep].cpu().numpy(), scores[keep].cpu().numpy()))
        return results


def _iou(a: torch.Tensor, b: torch.Tensor) -> float:
    ix = max(0.0, float(min(a[2], b[2]) - max(a[0], b[0])))
    iy = max(0.0, float(min(a[3], b[3]) - max(a[1], b[1])))
    inter = ix * iy
    union = float((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1])) - inter
    return inter / union if union > 0 else 0.0


class IQA:
    """No-reference IQA on crops via pyiqa (TOPIQ-NR, MUSIQ) and full-reference LPIPS."""

    def __init__(self, device: str = "cuda:0", nr_metrics: Sequence[str] = ("topiq_nr", "musiq")):
        import pyiqa

        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.nr = {}
        for name in nr_metrics:
            try:
                self.nr[name] = pyiqa.create_metric(name, device=self.device, as_loss=False)
            except Exception as e:  # keep going without that metric
                print(f"[IQA] {name} unavailable: {e}")
        try:
            self.lpips_metric = pyiqa.create_metric("lpips", device=self.device, as_loss=False)
        except Exception as e:
            print(f"[IQA] lpips unavailable: {e}")
            self.lpips_metric = None

    @staticmethod
    def _to_tensor(image: Image.Image, device) -> torch.Tensor:
        arr = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
        return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)

    @torch.no_grad()
    def score(self, crop: Image.Image) -> Dict[str, float]:
        x = self._to_tensor(crop, self.device)
        return {name: float(m(x).item()) for name, m in self.nr.items()}

    @torch.no_grad()
    def lpips(self, a: Image.Image, b: Image.Image, size: int = 512) -> float:
        if self.lpips_metric is None:
            return float("nan")
        ta = self._to_tensor(a.resize((size, size), Image.Resampling.BICUBIC), self.device)
        tb = self._to_tensor(b.resize((size, size), Image.Resampling.BICUBIC), self.device)
        return float(self.lpips_metric(ta, tb).item())


class PickScorer:
    """PickScore v1 (CLIP-H fine-tuned on human preferences)."""

    def __init__(self, device: str = "cuda:0", model_id: str = "yuvalkirstain/PickScore_v1",
                 processor_id: str = "laion/CLIP-ViT-H-14-laion2B-s32B-b79K"):
        from transformers import AutoModel, AutoProcessor

        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.processor = AutoProcessor.from_pretrained(processor_id)
        self.model = AutoModel.from_pretrained(model_id, torch_dtype=dtype).to(self.device).eval()
        self.dtype = dtype

    @torch.no_grad()
    def score(self, image: Image.Image, prompt: str) -> float:
        img = self.processor(images=image.convert("RGB"), return_tensors="pt")["pixel_values"].to(self.device, self.dtype)
        txt = self.processor(text=[prompt], padding=True, truncation=True, max_length=77, return_tensors="pt").to(self.device)
        # Full forward: image_embeds / text_embeds are the projected features in every transformers version
        # (get_*_features returns an output object instead of a tensor in transformers 5).
        out = self.model(pixel_values=img, **txt)
        ie = F.normalize(out.image_embeds.float(), dim=-1)
        te = F.normalize(out.text_embeds.float(), dim=-1)
        return float(self.model.logit_scale.exp().float() * (ie @ te.T)[0, 0])


class EvalSuite:
    """All evaluators behind one object. Pass use_* = False to skip heavy models (e.g. for CPU tests)."""

    def __init__(self, device: str = "cuda:0", use_detector: bool = True, use_iqa: bool = True,
                 use_pickscore: bool = True, use_clip: bool = True):
        self.detector = self._try(lambda: Detector(device=device), "OWLv2") if use_detector else None
        self.iqa = self._try(lambda: IQA(device=device), "pyiqa") if use_iqa else None
        self.pick = self._try(lambda: PickScorer(device=device), "PickScore") if use_pickscore else None
        self.clip = self._try(lambda: SemanticEvaluator(device=device), "CLIP") if use_clip else None

    @staticmethod
    def _try(fn, name):
        try:
            return fn()
        except Exception as e:
            print(f"[EvalSuite] {name} disabled: {type(e).__name__}: {e}")
            return None

    def detect(self, image: Image.Image, phrases: List[str]):
        if self.detector is None:
            return [(np.zeros((0, 4)), np.zeros(0)) for _ in phrases]
        return self.detector.detect(image, phrases)

    def object_metrics(self, image: Image.Image, phrase: str, box: Box) -> Dict[str, float]:
        """Crop metrics for one object. `box` is the square crop box."""
        crop = image.crop(tuple(int(v) for v in box))
        row: Dict[str, float] = {"focus_hf": high_freq_energy(crop)}
        if self.clip is not None:
            row["focus_clip"] = self.clip.clip_score(crop, phrase)
            row["focus_clip_iqa"] = self.clip.clip_iqa(crop)
        if self.iqa is not None:
            row.update({f"focus_{k}": v for k, v in self.iqa.score(crop).items()})
        return row

    def image_metrics(self, image: Image.Image, prompt: str) -> Dict[str, float]:
        row: Dict[str, float] = {}
        if self.clip is not None:
            row["full_clip"] = self.clip.clip_score(image, prompt)
        if self.pick is not None:
            row["pickscore"] = self.pick.score(image, prompt)
        return row

    def lpips(self, a: Image.Image, b: Image.Image) -> float:
        return self.iqa.lpips(a, b) if self.iqa is not None else float("nan")
