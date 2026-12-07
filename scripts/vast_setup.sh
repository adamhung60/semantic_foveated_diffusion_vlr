#!/usr/bin/env bash
# One-time setup on a fresh Vast.ai "PyTorch NGC" instance (RTX 5090, CUDA 13), run from the repo root (/root/sfd).
# Keeps NVIDIA's PyTorch build: DiffSynth and pyiqa are installed without dependencies, the rest explicitly.
set -euo pipefail

export DIFFSYNTH_DOWNLOAD_SOURCE=HuggingFace DIFFSYNTH_MODEL_BASE_PATH=/root/models HF_HUB_ENABLE_HF_TRANSFER=1
grep -q DIFFSYNTH_MODEL_BASE_PATH ~/.bashrc || \
  echo 'export DIFFSYNTH_DOWNLOAD_SOURCE=HuggingFace DIFFSYNTH_MODEL_BASE_PATH=/root/models HF_HUB_ENABLE_HF_TRANSFER=1 PYTHONUNBUFFERED=1' >> ~/.bashrc

TORCH_BEFORE=$(python -c "import torch; print(torch.__version__)")
pip install -q --no-deps git+https://github.com/modelscope/DiffSynth-Studio.git pyiqa spandrel facexlib  # facexlib: pyiqa's TOPIQ imports it
pip install -q transformers "imageio[ffmpeg]" safetensors einops modelscope ftfy pandas accelerate peft \
    "entropack>=0.1.7" opencv-python-headless scipy matplotlib hf_transfer \
    timm addict lmdb yapf icecream scikit-image filterpy
TORCH_AFTER=$(python -c "import torch; print(torch.__version__)")
[ "$TORCH_BEFORE" = "$TORCH_AFTER" ] || { echo "ERROR: torch changed $TORCH_BEFORE -> $TORCH_AFTER"; exit 1; }

python -c "import torch; print('torch', torch.__version__, 'gpu', torch.cuda.get_device_name(0))"
python -c "from diffsynth.pipelines.flux2_image import Flux2ImagePipeline; import src.semantic_foveation.pipeline, pyiqa, spandrel; print('imports OK')"

# Download every model now (~25 GB) so a failure shows up in minute 1, not mid-session.
python scripts/prefetch_models.py
df -h /root | tail -1
