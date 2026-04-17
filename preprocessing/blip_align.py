"""
BLIP / Chinese-CLIP 图像–文本侧车向量（供 AM3 Strong 拼接或作为第 4 token）。

**BLIP（默认）**：使用 HuggingFace `BlipForImageTextRetrieval`（推荐权重 `Salesforce/blip-itm-base-coco`）。
- 视觉：ViT Transformer 输出 patch 序列；
- 文本：BERT 系 Encoder 以 **视觉特征为 encoder_hidden_states** 做 **交叉注意力**（真正的图文融合 Transformer）；
- 侧车：融合序列经 **cls / mean** 池化，与 **ITM 头 2 维 logits** 拼接后，线性投影到 `out_dim` 并 L2 归一。

**Chinese-CLIP**：中文场景可选，双塔对齐后拼接投影。

切换 ITM 权重后 **须重跑** `python -m preprocessing.cache_blip_manifest`（旧缓存向量空间不兼容）。

依赖：transformers, torch, Pillow
"""

from __future__ import annotations

import os
import random
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

Pooling = Literal["cls", "mean"]
Backend = Literal["blip", "chinese_clip"]

# 与 BLIP ITM 预训练权重匹配的默认模型（图文匹配 Transformer，权重完整加载）
DEFAULT_BLIP_MODEL = "Salesforce/blip-itm-base-coco"


class _Projector(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, seed: int = 42):
        super().__init__()
        rng = random.Random(seed)
        torch.manual_seed(seed)
        self.lin = nn.Linear(in_dim, out_dim, bias=True)
        with torch.no_grad():
            for p in self.lin.parameters():
                if p.dim() > 1:
                    nn.init.xavier_uniform_(p)
                else:
                    nn.init.zeros_(p)
        torch.manual_seed(rng.randint(0, 2**31 - 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin(x)


class BlipSemanticEncoder:
    """
    基于 BLIP **Image-Text Matching** 分支：交叉注意力融合 + ITM logits，再投影到 `out_dim`。
    """

    def __init__(
        self,
        model_name: str = DEFAULT_BLIP_MODEL,
        device: str | torch.device = "cpu",
        out_dim: int = 256,
        proj_seed: int = 42,
        *,
        pooling: Pooling = "mean",
    ):
        from transformers import BlipForImageTextRetrieval, BlipProcessor

        self.device = torch.device(device)
        self.pooling = pooling
        if not os.environ.get("HF_ENDPOINT"):
            os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
        os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "300")

        self.processor = BlipProcessor.from_pretrained(model_name)
        self.model = BlipForImageTextRetrieval.from_pretrained(model_name).to(self.device).eval()

        hidden = int(self.model.config.text_config.hidden_size)
        # 融合序列表征 + ITM 二元 logits（匹配/不匹配）
        self.proj = _Projector(hidden + 2, out_dim, seed=proj_seed).to(self.device).eval()
        self.out_dim = out_dim

    @torch.inference_mode()
    def encode_pil(self, image_rgb: Image.Image, text: str) -> torch.Tensor:
        if not (text or "").strip():
            text = "a video frame"
        inputs = self.processor(
            images=image_rgb,
            text=text[:500],
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=77,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        out = self.model(
            input_ids=inputs["input_ids"],
            pixel_values=inputs["pixel_values"],
            attention_mask=inputs.get("attention_mask"),
            use_itm_head=True,
            return_dict=True,
        )
        q = out.question_embeds
        if q is None:
            raise RuntimeError("BLIP ITM 未返回 question_embeds，请检查 transformers 版本与模型权重")
        q = q.float()
        mask = inputs["attention_mask"].unsqueeze(-1).float()
        if self.pooling == "mean":
            fused = (q * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        else:
            fused = q[:, 0, :]
        itm = out.itm_score.float()
        vec = torch.cat([fused, itm], dim=-1)
        z = self.proj(vec)
        z = F.normalize(z, dim=-1)
        return z.squeeze(0).cpu()

    def encode_bgr_frame(self, frame_bgr: np.ndarray, text: str) -> torch.Tensor:
        rgb = Image.fromarray(frame_bgr[:, :, ::-1])
        return self.encode_pil(rgb, text)


class ChineseClipSemanticEncoder:
    """中文 CLIP：图文各一路 Transformer，取对齐空间向量再投影到 out_dim。"""

    def __init__(
        self,
        model_name: str = "OFA-Sys/chinese-clip-vit-base-patch16",
        device: str | torch.device = "cpu",
        out_dim: int = 256,
        proj_seed: int = 42,
    ):
        from transformers import ChineseCLIPModel, ChineseCLIPProcessor

        self.device = torch.device(device)
        if not os.environ.get("HF_ENDPOINT"):
            os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
        os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "300")

        self.processor = ChineseCLIPProcessor.from_pretrained(model_name)
        self.model = ChineseCLIPModel.from_pretrained(model_name).to(self.device).eval()
        emb_dim = int(self.model.config.projection_dim)
        self.proj = _Projector(emb_dim * 2, out_dim, seed=proj_seed).to(self.device).eval()
        self.out_dim = out_dim

    @torch.inference_mode()
    def encode_pil(self, image_rgb: Image.Image, text: str) -> torch.Tensor:
        if not (text or "").strip():
            text = "视频画面"
        inputs = self.processor(
            images=image_rgb,
            text=text[:500],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=64,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        out = self.model(**inputs)
        ie = F.normalize(out.image_embeds.float(), dim=-1)
        te = F.normalize(out.text_embeds.float(), dim=-1)
        pair = torch.cat([ie, te], dim=-1)
        z = self.proj(pair)
        z = F.normalize(z, dim=-1)
        return z.squeeze(0).cpu()

    def encode_bgr_frame(self, frame_bgr: np.ndarray, text: str) -> torch.Tensor:
        rgb = Image.fromarray(frame_bgr[:, :, ::-1])
        return self.encode_pil(rgb, text)


def load_blip_encoder(
    device: str = "cpu",
    model_name: str = DEFAULT_BLIP_MODEL,
    out_dim: int = 256,
    *,
    backend: Backend = "blip",
    pooling: Pooling = "mean",
) -> BlipSemanticEncoder | ChineseClipSemanticEncoder:
    """
    构造侧车编码器。`pooling` 仅对 backend=blip（ITM 融合序列）生效：cls 或 对文本侧 token 掩码均值。
    """
    b = (backend or "blip").strip().lower()
    if b in ("chinese_clip", "chinese-clip", "cn_clip"):
        mn = (model_name or "").strip()
        if not mn or mn == DEFAULT_BLIP_MODEL:
            mn = "OFA-Sys/chinese-clip-vit-base-patch16"
        return ChineseClipSemanticEncoder(model_name=mn, device=device, out_dim=out_dim)
    mn = (model_name or "").strip() or DEFAULT_BLIP_MODEL
    return BlipSemanticEncoder(model_name=mn, device=device, out_dim=out_dim, pooling=pooling)
