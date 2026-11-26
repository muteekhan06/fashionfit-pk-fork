"""Shared resize/padding geometry; unpad predictions before restoration."""
import numpy as np
from PIL import Image
PREPROCESS_VERSION = 'letterbox512_unpad_r2'

def letterbox_image(image, size=(512, 512), fill=(128, 128, 128)):
    w, h = image.size; cw, ch = size
    scale = min(cw / w, ch / h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    left, top = (cw - nw) // 2, (ch - nh) // 2
    canvas = Image.new('RGB', size, fill)
    canvas.paste(image.convert('RGB').resize((nw, nh), Image.Resampling.BILINEAR), (left, top))
    return canvas, dict(original_width=w, original_height=h, canvas_width=cw, canvas_height=ch,
                        left=left, top=top, width=nw, height=nh)

def pad_mask(mask, geo, fill=255):
    arr = np.asarray(mask)
    if arr.shape != (geo['original_height'], geo['original_width']):
        raise ValueError('Mask/image dimensions differ.')
    out = np.full((geo['canvas_height'], geo['canvas_width']), fill, dtype=np.uint8)
    resized = Image.fromarray(arr.astype(np.uint8)).resize((geo['width'], geo['height']), Image.Resampling.NEAREST)
    out[geo['top']:geo['top'] + geo['height'], geo['left']:geo['left'] + geo['width']] = np.asarray(resized)
    return out

def restore_mask(mask, geo):
    mask = np.asarray(mask)
    if mask.shape != (geo['canvas_height'], geo['canvas_width']):
        raise ValueError('Prediction is not at canvas resolution.')
    crop = mask[geo['top']:geo['top'] + geo['height'], geo['left']:geo['left'] + geo['width']]
    return np.asarray(Image.fromarray(crop.astype(np.uint8)).resize(
        (geo['original_width'], geo['original_height']), Image.Resampling.NEAREST))

def restore_logits(logits, geo):
    import torch.nn.functional as F
    canvas = F.interpolate(logits, size=(geo['canvas_height'], geo['canvas_width']), mode='bilinear', align_corners=False)
    crop = canvas[..., geo['top']:geo['top'] + geo['height'], geo['left']:geo['left'] + geo['width']]
    return F.interpolate(crop, size=(geo['original_height'], geo['original_width']), mode='bilinear', align_corners=False)
