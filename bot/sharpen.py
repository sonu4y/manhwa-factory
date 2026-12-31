"""Redraws small animated frames in full HD with clean, crisp outlines (Real-ESRGAN, anime video model, BSD 3-Clause)."""
from pathlib import Path

import cv2
import numpy as np

WEIGHTS = Path(__file__).parent.parent / "assets" / "realesr-animevideov3.pth"
_net = None


def _load():
    import torch
    import torch.nn.functional as F
    from torch import nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            layers = [nn.Conv2d(3, 64, 3, 1, 1), nn.PReLU(64)]
            for _ in range(16):
                layers += [nn.Conv2d(64, 64, 3, 1, 1), nn.PReLU(64)]
            self.body = nn.Sequential(*layers, nn.Conv2d(64, 48, 3, 1, 1))

        def forward(self, x):
            return F.pixel_shuffle(self.body(x), 4) + F.interpolate(x, scale_factor=4, mode="nearest")

    net = Net()
    net.load_state_dict(torch.load(WEIGHTS, map_location="cpu")["params"])
    return net.eval().to("cuda" if torch.cuda.is_available() else "cpu", memory_format=torch.channels_last)


def sharpen(frame, width=1920, amount=0.55):
    """One RGB frame in, the same frame `width` pixels wide out. All of the network's version makes the lines too thick."""
    global _net
    import torch
    _net = _net or _load()
    dev = next(_net.parameters()).device
    x = torch.from_numpy(np.ascontiguousarray(frame)).permute(2, 0, 1)[None].to(dev).float().div(255).to(memory_format=torch.channels_last)
    with torch.inference_mode(), torch.autocast(dev.type, dtype=torch.bfloat16):
        y = _net(x)
    y = (y[0].float().clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()
    size = width, round(width * frame.shape[0] / frame.shape[1])
    crisp = cv2.resize(y, size, interpolation=cv2.INTER_AREA)
    return cv2.addWeighted(crisp, amount, cv2.resize(frame, size, interpolation=cv2.INTER_CUBIC), 1 - amount, 0)
