"""Download every model the experiments use, then exit (run once per fresh machine; ~25 GB).

FLUX.2-klein-base-4B goes to $DIFFSYNTH_MODEL_BASE_PATH in the layout DiffSynth expects; everything else to the
HuggingFace cache. Prints one OK/FAIL line per model.
"""

import os
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def step(name, fn):
    try:
        fn()
        print(f"OK    {name}", flush=True)
    except Exception as e:
        print(f"FAIL  {name}: {type(e).__name__}: {e}", flush=True)
        return False
    return True


def main():
    from huggingface_hub import hf_hub_download, snapshot_download

    base = os.environ.get("DIFFSYNTH_MODEL_BASE_PATH", "/root/models")
    ok = True
    ok &= step("FLUX.2-klein-base-4B", lambda: snapshot_download(
        "black-forest-labs/FLUX.2-klein-base-4B", allow_patterns=["transformer/*", "text_encoder/*", "vae/*", "tokenizer/*", "*.json"],
        local_dir=os.path.join(base, "black-forest-labs", "FLUX.2-klein-base-4B")))
    for f in ["image/fov_random.safetensors", "image/fov_bbox.safetensors", "image/fov_saliency.safetensors", "image/no_fov.safetensors"]:
        ok &= step(f"LoRA {f}", lambda f=f: hf_hub_download("bchao1/foveated-diffusion", f))
    for repo in ["CIDAS/clipseg-rd64-refined", "google/owlv2-base-patch16-ensemble", "openai/clip-vit-base-patch32",
                 "yuvalkirstain/PickScore_v1", "laion/CLIP-ViT-H-14-laion2B-s32B-b79K"]:
        pats = ["*.json", "*.txt", "*.safetensors"]
        if repo == "openai/clip-vit-base-patch32":
            pats.append("pytorch_model.bin")  # this repo has no safetensors
        if "laion" in repo:
            pats = ["*.json", "*.txt"]  # processor/tokenizer only (PickScore brings its own weights)
        ok &= step(repo, lambda r=repo, p=pats: snapshot_download(r, allow_patterns=p))

    def iqa():
        import pyiqa
        import torch

        for m in ("topiq_nr", "musiq", "lpips"):
            pyiqa.create_metric(m, device=torch.device("cpu"))

    ok &= step("pyiqa topiq_nr / musiq / lpips weights", iqa)

    def esrgan():
        path = os.path.expanduser("~/.cache/sfd/RealESRGAN_x2plus.pth")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if not os.path.exists(path):
            urllib.request.urlretrieve("https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth", path)

    ok &= step("Real-ESRGAN x2plus", esrgan)
    print("ALL OK" if ok else "SOME DOWNLOADS FAILED", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
