"""Real garment-conditioned CatVTON; no generic inpainting fallback.

Official source: https://huggingface.co/spaces/zhengchong/CatVTON
Author weights: https://huggingface.co/zhengchong/CatVTON (CC-BY-NC-SA-4.0).
"""
import importlib
import hashlib
import os
import sys
import time
from pathlib import Path
import numpy as np
from PIL import Image
from .geometry import letterbox_image, pad_mask

SOURCE_FILES = ('model/pipeline.py', 'model/attn_processor.py', 'model/utils.py',
                'utils.py', 'resource/img/NSFW.jpg')

def verify_source_file(origin, expected, name):
    """Compare exact file identity, not containment of resolved snapshot paths."""
    try:
        valid = origin is not None and Path(origin).samefile(expected)
    except OSError:
        valid = False
    if not valid:
        raise RuntimeError(f'CatVTON source provenance mismatch for {name}: loaded {origin}; expected {expected}. Restart the VTON subprocess; no fallback is allowed.')

def materialize_source(snapshot, revision):
    """Dereference only the pinned author's small code/assets, never model weights.

    HF snapshots symlink into blobs/. Besides provenance, upstream's
    realpath(__file__) requires regular files to find resource/img/NSFW.jpg.
    """
    cache = Path(os.environ.get('FASHIONFIT_SOURCE_CACHE', str(Path.home()/'.cache/fashionfit/catvton_source')))
    destination = cache/revision
    for relative in SOURCE_FILES:
        original = snapshot/relative
        content = original.read_bytes()
        target = destination/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.is_file() or target.is_symlink() or target.read_bytes() != content:
            temporary = target.with_name(target.name+'.tmp')
            temporary.write_bytes(content)
            temporary.replace(target)
        if hashlib.sha256(target.read_bytes()).digest() != hashlib.sha256(content).digest():
            raise RuntimeError(f'CatVTON materialized source hash mismatch: {relative}')
    return destination

class CatVtonAdapter:
    LOADER_VERSION = 'hf-cache-files-v2-2026-11-19'
    HF_REPO = 'zhengchong/CatVTON'
    HF_REVISION = '2969fcf85fe62f2036605716f0b56f0b81d01d79'
    CODE_REPO = 'zhengchong/CatVTON'
    CODE_REVISION = '24a6952918a8c6168b89ae32ad61e7e447e3987b'
    BASE_REVISION = '8a4288a76071f7280aedbdb3253bdb9e9d5d84bb'
    VAE_REVISION = '31f26fdeee1355a5c34592e401dd41e45d25a493'

    def __init__(self):
        self.pipe = None
        self.safety_placeholder = None

    def load(self):
        import torch
        from huggingface_hub import snapshot_download
        if not torch.cuda.is_available():
            raise RuntimeError('Run genuine CatVTON on a Colab GPU.')
        snapshot = Path(snapshot_download(self.CODE_REPO, repo_type='space', revision=self.CODE_REVISION,
            allow_patterns=list(SOURCE_FILES)))
        source = materialize_source(snapshot, self.CODE_REVISION)
        print(f'CatVTON loader: {self.LOADER_VERSION}; pinned source prepared at {source}', flush=True)
        for name, relative in [('model', 'model/__init__.py'), ('utils', 'utils.py'),
                ('model.pipeline','model/pipeline.py'), ('model.utils','model/utils.py'),
                ('model.attn_processor','model/attn_processor.py')]:
            if name in sys.modules:
                origin = getattr(sys.modules[name], '__file__', None)
                if origin or name != 'model':
                    verify_source_file(origin, source/relative, name)
                elif not any(Path(p).resolve() == (source/'model').resolve() for p in getattr(sys.modules[name], '__path__', [])):
                    raise RuntimeError('Conflicting model namespace. Restart the VTON subprocess.')
        sys.path.insert(0, str(source))
        importlib.invalidate_caches()
        module = importlib.import_module('model.pipeline')
        verify_source_file(module.__file__, source/'model/pipeline.py', 'model.pipeline')
        base = snapshot_download('runwayml/stable-diffusion-inpainting', revision=self.BASE_REVISION,
            allow_patterns=['scheduler/scheduler_config.json','feature_extractor/preprocessor_config.json',
                'unet/config.json','unet/diffusion_pytorch_model.bin',
                'safety_checker/config.json','safety_checker/pytorch_model.bin'])
        attn = Path(snapshot_download(self.HF_REPO, revision=self.HF_REVISION,
                                     allow_patterns=['mix-48k-1024/attention/*']))
        if not any(p.suffix in {'.bin', '.safetensors'} for p in (attn / 'mix-48k-1024/attention').glob('*')):
            raise FileNotFoundError('CatVTON attention weights are missing; refusing to generate.')
        vae = snapshot_download('stabilityai/sd-vae-ft-mse', revision=self.VAE_REVISION)
        original_vae = module.AutoencoderKL
        class PinnedVAE:
            @staticmethod
            def from_pretrained(name, **kwargs):
                if name != 'stabilityai/sd-vae-ft-mse':
                    raise ValueError('Unexpected upstream VAE identifier.')
                return original_vae.from_pretrained(vae, **kwargs)
        module.AutoencoderKL = PinnedVAE
        dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 and torch.cuda.is_bf16_supported() else torch.float16
        try:
            self.pipe = module.CatVTONPipeline(base_ckpt=base, attn_ckpt=str(attn), attn_ckpt_version='mix',
                weight_dtype=dtype, device='cuda', skip_safety_check=False, use_tf32=False)
        finally:
            module.AutoencoderKL = original_vae
        placeholder = source / 'resource/img/NSFW.jpg'
        if not placeholder.exists():
            raise FileNotFoundError('Official safety-placeholder asset is missing.')
        self.safety_placeholder = Image.open(placeholder).convert('RGB')

    def run_tryon(self, person_image, garment_image, target_mask, num_inference_steps=30, guidance_scale=2.5, seed=42):
        import torch
        if self.pipe is None:
            self.load()
        if person_image.size != target_mask.size:
            raise ValueError('Target mask must match the original target photograph.')
        person, geo = letterbox_image(person_image, (768, 1024), fill=(255, 255, 255))
        binary = np.where(np.asarray(target_mask.convert('L')) > 127, 255, 0).astype(np.uint8)
        if not binary.any():
            raise ValueError('Target edit mask is empty. Inspect cached target masks first.')
        mask = Image.fromarray(pad_mask(binary, geo, fill=0))
        garment, _ = letterbox_image(garment_image, (768, 1024), fill=(255, 255, 255))
        torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); start = time.perf_counter()
        images = self.pipe(image=person, condition_image=garment, mask=mask, height=1024, width=768,
            num_inference_steps=num_inference_steps, guidance_scale=guidance_scale,
            generator=torch.Generator(device='cuda').manual_seed(seed))
        torch.cuda.synchronize()
        result = images[0].convert('RGB')
        filtered = self.safety_placeholder is not None and np.array_equal(
            np.asarray(result), np.asarray(self.safety_placeholder.resize(result.size)))
        return dict(image=result, filtered=filtered, preprocessed_person=person, preprocessed_mask=mask,
                    seconds=round(time.perf_counter() - start, 4),
                    peak_vram_mb=round(torch.cuda.max_memory_allocated() / 1024 ** 2, 2))
