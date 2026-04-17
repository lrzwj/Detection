from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np
import torch
import torch.nn as nn


class MelSpectrogramCNN(nn.Module):
    """两层卷积 + 池化，将梅尔谱映射为固定维度（再经外部投影到 512）。"""

    def __init__(self, n_mels: int = 64, out_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, out_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def wav_to_mel_tensor(wav_path: Path, sr: int = 16000, n_mels: int = 64, n_fft: int = 1024, hop: int = 256) -> torch.Tensor:
    y, _ = librosa.load(str(wav_path), sr=sr, mono=True)
    if y.size == 0:
        return torch.zeros(1, n_mels, 64)
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=n_fft, hop_length=hop, n_mels=n_mels)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    mel_db = mel_db.astype(np.float32)
    # 时间维统一到 64
    t = mel_db.shape[1]
    target_t = 64
    if t < target_t:
        pad = np.zeros((n_mels, target_t - t), dtype=np.float32)
        mel_db = np.concatenate([mel_db, pad], axis=1)
    elif t > target_t:
        mel_db = mel_db[:, :target_t]
    x = torch.from_numpy(mel_db).unsqueeze(0)
    return x


def encode_audio_mel(
    wav_path: Path | None,
    mel_cnn: MelSpectrogramCNN,
    device: torch.device,
) -> torch.Tensor:
    if wav_path is None or not wav_path.exists():
        with torch.inference_mode():
            z = mel_cnn(torch.zeros(1, 1, 64, 64, device=device))
        return z.squeeze(0).cpu()
    mel = wav_to_mel_tensor(wav_path)
    x = mel.unsqueeze(0).to(device)
    with torch.inference_mode():
        z = mel_cnn(x)
    return z.squeeze(0).cpu()
