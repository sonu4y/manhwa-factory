"""Estimates how far away each part of a picture is, so that the camera can move through it."""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

MODEL = "depth-anything/Depth-Anything-V2-Small-hf"
_kit = None


def depth_map(picture):
    """0 (far) to 1 (near) at a quarter of the picture's size. Kept next to the picture."""
    global _kit
    picture = Path(picture)
    saved = picture.with_suffix(".depth.png")
    if saved.exists():
        return cv2.imread(str(saved), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255
    import torch
    if _kit is None:
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        _kit = AutoImageProcessor.from_pretrained(MODEL), AutoModelForDepthEstimation.from_pretrained(MODEL).eval()
    im = Image.open(picture).convert("RGB")
    with torch.inference_mode():
        d = _kit[1](**_kit[0](images=im, return_tensors="pt")).predicted_depth[0].float().numpy()
    d = cv2.resize(d, (im.width // 4, im.height // 4), interpolation=cv2.INTER_CUBIC)
    d = np.clip((d - np.percentile(d, 2)) / max(1e-6, np.percentile(d, 98) - np.percentile(d, 2)), 0, 1)
    d = cv2.dilate(d, np.ones((9, 9)))                         # keep outlines on the near side, then soften the edge
    d = cv2.GaussianBlur(d, (0, 0), 6)
    cv2.imwrite(str(saved), (d * 255).astype(np.uint8))
    return d
