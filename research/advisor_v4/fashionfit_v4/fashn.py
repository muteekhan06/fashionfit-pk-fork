"""FASHN VTON v1.5 adapter using official fashn-AI/fashn-vton-1.5 public API."""

from __future__ import annotations

import shutil
import time
from pathlib import Path
from typing import Any

from PIL import Image


class FashnVtonAdapter:
    REPO_URL = "https://github.com/fashn-AI/fashn-vton-1.5"
    COMMIT_SHA = "7c0f10af3f91ad4048fe9729c470a13ef905d25a"
    HF_WEIGHTS = "fashn-ai/fashn-vton-1.5"
    HF_REVISION = "7720683168567eb5a2a4c67f15116c6e29c83ded"
    DWPOSE_REPO = "yzd-v/DWPose"
    DWPOSE_REVISION = "1a7144101628d69ee7a3768d1ee3a094070dc388"

    def __init__(self, weights_dir: str | Path | None = None) -> None:
        self.weights_dir = str(weights_dir) if weights_dir else None
        self.pipeline = None

    def load(self) -> None:
        import torch
        from huggingface_hub import hf_hub_download, snapshot_download

        if not torch.cuda.is_available():
            raise RuntimeError("FASHN VTON v1.5 requires CUDA GPU on Colab.")
        try:
            from fashn_vton import TryOnPipeline
        except ImportError as exc:
            raise ImportError(
                f"fashn_vton not installed. Install via: pip install git+{self.REPO_URL}.git@{self.COMMIT_SHA}"
            ) from exc

        if not self.weights_dir:
            self.weights_dir = snapshot_download(self.HF_WEIGHTS, revision=self.HF_REVISION)

        dwpose_dir = Path(self.weights_dir) / "dwpose"
        dwpose_dir.mkdir(parents=True, exist_ok=True)
        for fname in ("yolox_l.onnx", "dw-ll_ucoco_384.onnx"):
            target = dwpose_dir / fname
            if not target.exists():
                cached = hf_hub_download(repo_id=self.DWPOSE_REPO, filename=fname, revision=self.DWPOSE_REVISION)
                shutil.copy2(cached, target)

        self.pipeline = TryOnPipeline(weights_dir=self.weights_dir)

    def run_tryon(
        self,
        person_image: Image.Image,
        garment_image: Image.Image,
        category: str = "tops",
        garment_photo_type: str = "flat-lay",
        num_timesteps: int = 30,
        guidance_scale: float = 1.5,
        seed: int = 42,
    ) -> dict[str, Any]:
        import torch

        if self.pipeline is None:
            self.load()
        t0 = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        result = self.pipeline(
            person_image=person_image.convert("RGB"),
            garment_image=garment_image.convert("RGB"),
            category=category,
            garment_photo_type=garment_photo_type,
            num_timesteps=num_timesteps,
            guidance_scale=guidance_scale,
            seed=seed,
        )
        torch.cuda.synchronize()
        out_img = result.images[0] if hasattr(result, "images") else result
        return {
            "image": out_img,
            "seconds": round(time.perf_counter() - t0, 4),
            "peak_vram_mb": round(torch.cuda.max_memory_allocated() / (1024**2), 2),
        }
