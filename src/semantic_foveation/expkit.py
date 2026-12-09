"""Experiment bookkeeping shared by all experiment scripts.

Layout of one experiment (outputs/experiments/<date>_<name>/):
  config.json        arguments, method list, GPU / library versions, code hash
  code_snapshot.tgz  src/ + scripts/ exactly as run
  env.txt            pip freeze + nvidia-smi
  results.csv        one row per (scene, method[, object]); rewritten after every scene (crash-safe)
  status.json        progress (scenes done / total, last update)
  run.log            everything printed through Experiment.log
  images/<id>/       <method>.jpg (q95, for viewing) and mask_<method>.png (HR region, 1 = high-res)
  png/<id>/          <method>.png (lossless originals; pulled to the laptop only on request)
  arrays/<id>.npz    raw arrays (CLIPSeg heatmaps, attention maps, masks) for offline re-analysis
  videos/            MP4s of denoising trajectories
  summary.md         written at the end by the experiment script

Resume: a scene whose images/<id>/DONE marker exists is skipped on restart, and its CSV rows are kept.
"""

import datetime as _dt
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import time
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd
from PIL import Image

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _code_hash(paths: Iterable[str]) -> str:
    h = hashlib.sha1()
    for root in paths:
        for dirpath, _, files in sorted(os.walk(root)):
            if "__pycache__" in dirpath:
                continue
            for f in sorted(files):
                if f.endswith((".py", ".sh")):
                    with open(os.path.join(dirpath, f), "rb") as fh:
                        h.update(f.encode())
                        h.update(fh.read())
    return h.hexdigest()[:12]


def _cmd(args: List[str]) -> str:
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=60).stdout
    except Exception as e:
        return f"<{args[0]} failed: {e}>"


class Experiment:
    def __init__(self, name: str, args, methods: List[str], root: str = "outputs/experiments",
                 date: Optional[str] = None, extra_config: Optional[Dict] = None):
        date = date or os.environ.get("SFD_SESSION_DATE") or _dt.date.today().isoformat()
        self.name = name
        self.dir = os.path.join(REPO_ROOT, root, f"{date}_{name}") if not os.path.isabs(root) else os.path.join(root, f"{date}_{name}")
        for sub in ("images", "png", "arrays", "videos"):
            os.makedirs(os.path.join(self.dir, sub), exist_ok=True)
        self.csv_path = os.path.join(self.dir, "results.csv")
        self.log_path = os.path.join(self.dir, "run.log")
        self.methods = list(methods)
        self.rows: List[Dict] = []
        if os.path.exists(self.csv_path):
            prev = pd.read_csv(self.csv_path)
            done = {int(i) for i in self.done_ids()}
            self.rows = [r for r in prev.to_dict("records") if int(r["id"]) in done]
        self._t0 = time.time()
        self._write_config(args, extra_config or {})

    # ---------- setup records ----------
    def _write_config(self, args, extra: Dict):
        import torch

        cfg = {
            "experiment": self.name,
            "started": _dt.datetime.now().isoformat(timespec="seconds"),
            "argv": sys.argv,
            "args": vars(args) if args is not None else {},
            "methods": self.methods,
            "code_hash": _code_hash([os.path.join(REPO_ROOT, "src"), os.path.join(REPO_ROOT, "scripts")]),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            **extra,
        }
        path = os.path.join(self.dir, "config.json")
        if os.path.exists(path):  # keep the first config, log restarts
            with open(path) as f:
                old = json.load(f)
            old.setdefault("restarts", []).append(cfg["started"])
            cfg = old
        with open(path, "w") as f:
            json.dump(cfg, f, indent=2, default=str)
        snap = os.path.join(self.dir, "code_snapshot.tgz")
        if not os.path.exists(snap):
            with tarfile.open(snap, "w:gz") as tar:
                for sub in ("src", "scripts", "data"):
                    p = os.path.join(REPO_ROOT, sub)
                    if os.path.isdir(p):
                        tar.add(p, arcname=sub, filter=lambda ti: None if "__pycache__" in ti.name else ti)
        env = os.path.join(self.dir, "env.txt")
        if not os.path.exists(env):
            with open(env, "w") as f:
                f.write(_cmd(["nvidia-smi"]) + "\n" + _cmd([sys.executable, "-m", "pip", "freeze"]))

    # ---------- progress ----------
    def done_ids(self) -> List[int]:
        img_root = os.path.join(self.dir, "images")
        return sorted(int(d) for d in os.listdir(img_root)
                      if d.isdigit() and os.path.exists(os.path.join(img_root, d, "DONE")))

    def is_done(self, scene_id: int) -> bool:
        return os.path.exists(os.path.join(self.dir, "images", f"{scene_id:03d}", "DONE"))

    def log(self, msg: str):
        line = f"[{_dt.datetime.now().strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    # ---------- outputs ----------
    def scene_dir(self, scene_id: int, kind: str = "images") -> str:
        d = os.path.join(self.dir, kind, f"{scene_id:03d}")
        os.makedirs(d, exist_ok=True)
        return d

    def save_image(self, scene_id: int, method: str, image: Image.Image, png: bool = True):
        image = image.convert("RGB")
        image.save(os.path.join(self.scene_dir(scene_id), f"{method}.jpg"), quality=95)
        if png:
            image.save(os.path.join(self.scene_dir(scene_id, "png"), f"{method}.png"))

    def save_mask(self, scene_id: int, method: str, mask: np.ndarray):
        """Binary HR-region mask (any resolution) as a small PNG for the viewer overlay."""
        m = (np.asarray(mask) > 0.5).astype(np.uint8) * 255
        Image.fromarray(m).save(os.path.join(self.scene_dir(scene_id), f"mask_{method}.png"))

    def save_arrays(self, scene_id: int, **arrays):
        np.savez_compressed(os.path.join(self.dir, "arrays", f"{scene_id:03d}.npz"),
                            **{k: np.asarray(v) for k, v in arrays.items()})

    def add_rows(self, rows: List[Dict]):
        self.rows.extend(rows)

    def finish_scene(self, scene_id: int, n_total: int):
        """Persist CSV + status and mark the scene done (call after all images/rows of the scene exist)."""
        pd.DataFrame(self.rows).to_csv(self.csv_path, index=False)
        open(os.path.join(self.scene_dir(scene_id), "DONE"), "w").close()
        n_done = len(self.done_ids())
        elapsed = time.time() - self._t0
        with open(os.path.join(self.dir, "status.json"), "w") as f:
            json.dump({"done": n_done, "total": n_total, "elapsed_s": round(elapsed),
                       "updated": _dt.datetime.now().isoformat(timespec="seconds")}, f)

    def dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)

    def write_summary(self, text: str):
        with open(os.path.join(self.dir, "summary.md"), "w", encoding="utf-8") as f:
            f.write(text)
        self.log(f"summary written: {os.path.join(self.dir, 'summary.md')}")


def table_with_ci(df: pd.DataFrame, group: List[str], metrics: List[str], order: Optional[List] = None) -> str:
    """Markdown table: mean [95% CI] of each metric per group."""
    from .eval_plus import bootstrap_ci

    metrics = [m for m in metrics if m in df.columns]
    header = "| " + " | ".join(group + metrics) + " |\n|" + "---|" * (len(group) + len(metrics)) + "\n"
    lines = []
    keys = list(df.groupby(group, sort=False).groups.keys())
    if order is not None:
        keys = sorted(keys, key=lambda k: order.index(k if not isinstance(k, tuple) else k[0])
                      if (k if not isinstance(k, tuple) else k[0]) in order else len(order))
    for key in keys:
        sub = df
        kt = key if isinstance(key, tuple) else (key,)
        for g, v in zip(group, kt):
            sub = sub[sub[g] == v]
        cells = []
        for m in metrics:
            mean, lo, hi = bootstrap_ci(sub[m].astype(float).tolist())
            cells.append("—" if not np.isfinite(mean) else f"{mean:.3f} [{lo:.3f}, {hi:.3f}]")
        lines.append("| " + " | ".join([str(k) for k in kt] + cells) + " |")
    return header + "\n".join(lines) + "\n"
