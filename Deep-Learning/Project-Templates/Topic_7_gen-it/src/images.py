"""Image helpers: uint8 conversion, content hashes, thumbnails, PNG encoding.

The API returns full-size PNGs for display but persists only two things about a
sample: the sha256 of its exact pixels, and a 7x7 thumbnail (49 bytes, a 4x
average-pool) that is enough to recognise it in the audit view and useless for
recovering it. Nothing else about the pixels is stored.
"""
from __future__ import annotations

import base64
import hashlib
import io
from pathlib import Path

import numpy as np
import torch
from PIL import Image

THUMB_SIZE = 7


def to_uint8(x01: torch.Tensor) -> np.ndarray:
    """[N,1,H,W] or [1,H,W] floats in [0,1] -> uint8 [N,H,W] (or [H,W])."""
    arr = (x01.clamp(0, 1) * 255).round().to(torch.uint8).numpy()
    return arr[:, 0] if arr.ndim == 4 else arr[0]


def pixel_sha256(img_u8: np.ndarray) -> str:
    """sha256 of the raw uint8 pixels in row-major order (the asset hash in manifests)."""
    return hashlib.sha256(np.ascontiguousarray(img_u8, dtype=np.uint8).tobytes()).hexdigest()


def thumbnail(img_u8: np.ndarray) -> np.ndarray:
    """28x28 -> 7x7 by 4x4 average pooling."""
    h, w = img_u8.shape
    k = h // THUMB_SIZE
    return img_u8[:k * THUMB_SIZE, :k * THUMB_SIZE].reshape(THUMB_SIZE, k, THUMB_SIZE, k).mean((1, 3)).round().astype(np.uint8)


def thumb_b64(img_u8: np.ndarray) -> str:
    """The 49 thumbnail bytes, base64 (what is stored in gs_samples.thumb_b64)."""
    return base64.b64encode(thumbnail(img_u8).tobytes()).decode("ascii")


def png_b64(img_u8: np.ndarray, scale: int = 1) -> str:
    im = Image.fromarray(img_u8, "L")
    if scale > 1:
        im = im.resize((im.width * scale, im.height * scale), Image.NEAREST)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def save_grid(x01: torch.Tensor, path: Path, nrow: int = 8, pad: int = 2) -> None:
    """Tile [N,1,H,W] images into one PNG (no torchvision dependency)."""
    imgs = to_uint8(x01)
    n, h, w = imgs.shape
    rows = (n + nrow - 1) // nrow
    grid = np.full((rows * (h + pad) + pad, nrow * (w + pad) + pad), 255, dtype=np.uint8)
    for i, im in enumerate(imgs):
        r, c = divmod(i, nrow)
        grid[pad + r * (h + pad): pad + r * (h + pad) + h, pad + c * (w + pad): pad + c * (w + pad) + w] = im
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(grid, "L").resize((grid.shape[1] * 2, grid.shape[0] * 2), Image.NEAREST).save(path)
