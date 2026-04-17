from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as T


class FrameEncoder(nn.Module):
    """轻量 CNN：多帧平均前向，输出固定维度。"""

    def __init__(self, out_dim: int = 128):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, out_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)


def bgr_frames_to_batch(frames: list[np.ndarray], size: int = 224) -> torch.Tensor:
    """BGR OpenCV 帧 -> Nx3xHxW float 0..1。"""
    if not frames:
        return torch.zeros(1, 3, size, size)
    tfm = T.Compose(
        [
            T.Lambda(lambda im: torch.from_numpy(im).permute(2, 0, 1)[[2, 1, 0], :, :].float() / 255.0),
            T.Resize((size, size), antialias=True),
        ]
    )
    tensors = [tfm(f) for f in frames]
    return torch.stack(tensors, dim=0)


def encode_video_frames(
    frames: list[np.ndarray],
    encoder: FrameEncoder,
    device: torch.device,
    roi_fn,
) -> torch.Tensor:
    processed = [roi_fn(f) for f in frames] if frames else []
    batch = bgr_frames_to_batch(processed).to(device)
    with torch.inference_mode():
        feats = encoder(batch)
        z = feats.mean(dim=0)
    return z.cpu()
