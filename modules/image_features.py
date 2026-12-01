"""Task 3 - feature extraction for EuroSAT RGB images.

* traditional: HOG on the grey image + HSV colour histogram (+ optional LBP);
* deep learning: pooled features of ImageNet-pretrained backbones from ``timm``.
Dense features are cached as ``.npy`` in ``features/``.
"""
from __future__ import annotations

import os

import numpy as np

from . import config
from .utils import extract_and_cache, load_splits, save_splits  # noqa: F401  (re-exported)

DEFAULT_HOG_CFG = {"orientations": 9, "pixels_per_cell": (8, 8), "cells_per_block": (2, 2),
                   "block_norm": "L2-Hys"}


def default_workers() -> int:
    """DataLoader workers: 2 on Linux/Colab, 0 on Windows (spawned workers are slow there)."""
    return 0 if os.name == "nt" else min(2, os.cpu_count() or 1)


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_images(paths, size: int | None = None, progress: bool = True) -> np.ndarray:
    """Load images as one ``uint8`` array ``(N, H, W, 3)``; optionally resize to ``size``."""
    from PIL import Image
    from tqdm.auto import tqdm

    paths = list(paths)
    out = None
    for i, p in enumerate(tqdm(paths, desc="load images", disable=not progress, leave=False)):
        with Image.open(p) as im:
            im = im.convert("RGB")
            if size is not None and im.size != (size, size):
                im = im.resize((size, size), Image.BICUBIC)
            arr = np.asarray(im, dtype=np.uint8)
        if out is None:
            out = np.zeros((len(paths), *arr.shape), dtype=np.uint8)
        if arr.shape != out.shape[1:]:
            raise ValueError(f"{p}: shape {arr.shape} differs from {out.shape[1:]}; pass size=")
        out[i] = arr
    return out if out is not None else np.zeros((0, 0, 0, 3), dtype=np.uint8)


# --------------------------------------------------------------------------- #
# Traditional features
# --------------------------------------------------------------------------- #
def _hsv_hist(images: np.ndarray, bins: int) -> np.ndarray:
    """Per-image normalised histogram of each HSV channel -> ``(N, 3 * bins)``."""
    from skimage.color import rgb2hsv

    n = len(images)
    out = np.zeros((n, 3 * bins), dtype=np.float32)
    for start in range(0, n, 2000):
        chunk = images[start:start + 2000]
        hsv = rgb2hsv(chunk)                                     # floats in [0, 1]
        idx = np.clip((hsv * bins).astype(np.int64), 0, bins - 1)
        m, n_pix = len(chunk), chunk.shape[1] * chunk.shape[2]
        offset = (np.arange(m) * bins)[:, None]
        for ch in range(3):
            flat = idx[..., ch].reshape(m, -1) + offset
            hist = np.bincount(flat.ravel(), minlength=m * bins).reshape(m, bins)
            out[start:start + m, ch * bins:(ch + 1) * bins] = hist / n_pix
    return out


def hog_color_features(images: np.ndarray, hog_cfg: dict | None = None, color_bins: int = 16,
                       lbp: bool = False, progress: bool = True) -> np.ndarray:
    """Hand-crafted descriptor: HOG (grey) ++ HSV histogram (++ uniform LBP histogram).

    ``images``: uint8 ``(N, H, W, 3)``. ``color_bins=0`` disables the colour part.
    Returns a float32 matrix; see :func:`hog_color_layout` for the column ranges.
    """
    from skimage.color import rgb2gray
    from skimage.feature import hog, local_binary_pattern
    from tqdm.auto import tqdm

    cfg = {**DEFAULT_HOG_CFG, **(hog_cfg or {})}
    images = np.asarray(images)
    hog_rows, lbp_rows = [], []
    for img in tqdm(images, desc="HOG", disable=not progress, leave=False):
        gray = rgb2gray(img)
        hog_rows.append(hog(gray, orientations=cfg["orientations"],
                            pixels_per_cell=tuple(cfg["pixels_per_cell"]),
                            cells_per_block=tuple(cfg["cells_per_block"]),
                            block_norm=cfg["block_norm"], feature_vector=True))
        if lbp:
            codes = local_binary_pattern((gray * 255).astype(np.uint8), P=8, R=1, method="uniform")
            lbp_rows.append(np.bincount(codes.astype(np.int64).ravel(), minlength=10)[:10] / codes.size)
    parts = [np.asarray(hog_rows, dtype=np.float32).reshape(len(images), -1)]
    if color_bins:
        parts.append(_hsv_hist(images, color_bins))
    if lbp:
        parts.append(np.asarray(lbp_rows, dtype=np.float32).reshape(len(images), -1))
    return np.hstack(parts).astype(np.float32)


def hog_color_layout(image_shape=(64, 64, 3), hog_cfg: dict | None = None, color_bins: int = 16,
                     lbp: bool = False) -> dict:
    """Column ranges ``{"hog": slice, "color": slice, "lbp": slice}`` of the descriptor."""
    dummy = np.zeros((1, *image_shape), dtype=np.uint8)
    n_hog = hog_color_features(dummy, hog_cfg, color_bins=0, lbp=False, progress=False).shape[1]
    layout, pos = {"hog": slice(0, n_hog)}, n_hog
    if color_bins:
        layout["color"] = slice(pos, pos + 3 * color_bins)
        pos += 3 * color_bins
    if lbp:
        layout["lbp"] = slice(pos, pos + 10)
    return layout


# --------------------------------------------------------------------------- #
# Deep features
# --------------------------------------------------------------------------- #
def build_backbone(name: str, input_size: int | None = None, pretrained: bool = True,
                   num_classes: int = 0, **kwargs):
    """Create a ``timm`` model and its preprocessing config.

    ``num_classes=0`` returns the pooled feature vector. ``input_size`` overrides
    the network's default resolution (for the 64 / 128 / 224 ablation); for
    fixed-resolution models (ViT) it is forwarded as ``img_size`` so the position
    embeddings are resampled. ``crop_pct`` is forced to 1.0: a 64x64 satellite
    tile must be resized as a whole, not centre-cropped.
    Returns ``(model, data_cfg)`` with keys input_size, interpolation, mean, std, crop_pct.
    """
    import timm
    from timm.data import resolve_data_config

    model = None
    if input_size is not None:
        try:
            model = timm.create_model(name, pretrained=pretrained, num_classes=num_classes,
                                      img_size=input_size, **kwargs)
        except TypeError:           # CNNs accept any resolution and have no img_size argument
            model = None
    if model is None:
        model = timm.create_model(name, pretrained=pretrained, num_classes=num_classes, **kwargs)
    cfg = resolve_data_config({}, model=model)
    data_cfg = {"input_size": tuple(cfg["input_size"]), "interpolation": cfg.get("interpolation", "bicubic"),
                "mean": tuple(cfg["mean"]), "std": tuple(cfg["std"]), "crop_pct": 1.0}
    if input_size is not None:
        data_cfg["input_size"] = (3, int(input_size), int(input_size))
    return model, data_cfg


def make_transform(data_cfg: dict):
    """Evaluation transform (resize -> tensor -> normalise) for a backbone's data config."""
    from timm.data import create_transform

    return create_transform(input_size=data_cfg["input_size"], is_training=False,
                            interpolation=data_cfg["interpolation"], mean=data_cfg["mean"],
                            std=data_cfg["std"], crop_pct=data_cfg["crop_pct"])


class ImagePathDataset:
    """Map-style dataset: image path -> transformed tensor (and label when given)."""

    def __init__(self, paths, transform, labels=None):
        self.paths = list(paths)
        self.transform = transform
        self.labels = None if labels is None else [int(v) for v in labels]

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        from PIL import Image

        with Image.open(self.paths[i]) as im:
            x = self.transform(im.convert("RGB"))
        return x if self.labels is None else (x, self.labels[i])


def extract_deep_features(paths, backbone_name: str, input_size: int | None = None,
                          batch_size: int = 128, device: str | None = None,
                          num_workers: int | None = None, progress: bool = True) -> np.ndarray:
    """Pooled features of a frozen pretrained backbone for every image path.

    Uses the backbone's own normalisation and resolution (``input_size`` to
    override), mixed precision on GPU and ``torch.inference_mode``.
    Returns a float32 array ``(N, feature_dim)`` in the order of ``paths``.
    """
    import torch
    from torch.utils.data import DataLoader
    from tqdm.auto import tqdm

    device = device or config.get_device()
    model, data_cfg = build_backbone(backbone_name, input_size=input_size)
    model = model.to(device).eval()
    if device == "cuda":
        model = model.to(memory_format=torch.channels_last)
    workers = default_workers() if num_workers is None else num_workers
    loader = DataLoader(ImagePathDataset(paths, make_transform(data_cfg)), batch_size=batch_size,
                        shuffle=False, num_workers=workers, pin_memory=device == "cuda")
    feats = []
    with torch.inference_mode():
        for x in tqdm(loader, desc=f"features {backbone_name}", disable=not progress, leave=False):
            x = x.to(device, non_blocking=True)
            if device == "cuda":
                x = x.contiguous(memory_format=torch.channels_last)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
                f = model(x)
            feats.append(f.float().cpu().numpy())
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return np.concatenate(feats).astype(np.float32)


def feature_name(backbone_name: str, input_size: int | None = None) -> str:
    """File-name friendly id of a backbone, e.g. ``resnet50_tv2_in1k_s64``."""
    name = backbone_name.replace(".", "_").replace("/", "_")
    return f"{name}_s{input_size}" if input_size else name
