"""加载已训练 AM3（lite / strong），对 .pt 特征做前向。"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import torch

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from training.am3_strong_train import AM3StrongFusion  # noqa: E402
from training.am3_train import AM3LiteFusion  # noqa: E402


def _count_transformer_layers(state: dict) -> int:
    layer_ids: set[int] = set()
    for k in state:
        m = re.match(r"enc\.layers\.(\d+)\.", k)
        if m:
            layer_ids.add(int(m.group(1)))
    return max(layer_ids) + 1 if layer_ids else 2


def load_model(kind: str, ckpt: Path, n_classes: int, device: torch.device) -> torch.nn.Module:
    kind = (kind or "lite").lower().strip()
    state = torch.load(ckpt, map_location=device)
    if kind == "strong":
        d_model = int(state["proj_t.weight"].shape[0])
        nlayers = _count_transformer_layers(state)
        blip_as_token = "blip_in.weight" in state
        if blip_as_token:
            blip_dim = int(state["blip_in.weight"].shape[1])
            in_head = int(state["head.0.weight"].shape[1])
            if in_head != d_model:
                raise ValueError(f"strong ckpt inconsistent: head expects {in_head}, d_model={d_model}")
        else:
            in_head = int(state["head.0.weight"].shape[1])
            blip_dim = max(0, in_head - d_model)
        m = AM3StrongFusion(
            d_model=d_model,
            n_classes=n_classes,
            blip_dim=blip_dim,
            nlayers=nlayers,
            blip_as_token=blip_as_token,
        ).to(device)
        m.load_state_dict(state, strict=True)
    else:
        m = AM3LiteFusion(n_classes=n_classes).to(device)
        m.load_state_dict(state, strict=True)
    m.eval()
    return m


def _load_blip_tensor(
    cache_dir: Path | None,
    video_id: str | None,
    bd: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, dict]:
    """返回 (BLIP 侧车向量, 状态 dict)，供 API fusion_meta 与排障。"""
    info: dict = {
        "blip_dim_expected": bd,
        "video_id": video_id,
        "cache_dir": str(cache_dir) if cache_dir else None,
        "cache_path": None,
        "cache_hit": False,
        "vector_l2": 0.0,
    }
    b = torch.zeros(1, max(bd, 1), device=device, dtype=dtype)
    if bd <= 0:
        info["skip_reason"] = "model_has_no_blip_branch"
        return b, info
    if not cache_dir:
        info["skip_reason"] = "blip_cache_dir_not_configured"
        return b, info
    if not video_id or not str(video_id).strip():
        info["skip_reason"] = "video_id_missing_for_blip_lookup"
        return b, info
    p = cache_dir / f"{str(video_id).strip()}.pt"
    info["cache_path"] = str(p)
    if not p.is_file():
        info["skip_reason"] = "cache_file_missing"
        return b, info
    try:
        z = torch.load(p, map_location=device, weights_only=True).float().view(1, -1)
        if z.shape[-1] >= bd:
            b = z[:, :bd].to(dtype=dtype)
        else:
            b[:, : z.shape[-1]] = z.to(dtype=dtype)
        info["cache_hit"] = True
        info["vector_l2"] = float(b.float().norm().item())
    except Exception as ex:  # noqa: BLE001
        info["skip_reason"] = "cache_load_failed"
        info["load_error"] = str(ex)[:240]
    return b, info


def _vec_l2(x: torch.Tensor) -> float:
    return float(x.detach().float().squeeze(0).norm().item())


@torch.inference_mode()
def predict_features(
    model: torch.nn.Module,
    feat_path: Path,
    device: torch.device,
    kind: str,
    blip_cache_dir: Path | None = None,
    video_id: str | None = None,
    calibration: dict | None = None,
) -> tuple[list[float], list[float], dict]:
    """
    多模态前向：lite 为 text/image/audio 三路 AM3 融合；strong 在同权融合链上再拼 BLIP 侧车向量。

    返回 (probs, logits, fusion_meta)。fusion_meta 含 BLIP 缓存是否命中，便于与开题「BLIP+AM3」表述一致、可观测。
    """
    payload = torch.load(feat_path, map_location=device, weights_only=False)
    t = payload["text"].float().unsqueeze(0).to(device)
    i = payload["image"].float().unsqueeze(0).to(device)
    a = payload["audio"].float().unsqueeze(0).to(device)
    kind = (kind or "lite").lower().strip()
    rule_text = ""
    if isinstance(payload, dict):
        rt = payload.get("raw_text")
        if isinstance(rt, str) and rt.strip():
            rule_text = rt.strip()[:8000]
    fusion_meta: dict = {
        "model_kind": kind,
        "modalities_in_feature_pt": ["text", "image", "audio"],
        "blip": {},
        "description_zh": "",
        # 供 rules_engine 做关键词校正；响应前由路由 pop，避免把全文透出
        "_apply_rules_text": rule_text,
        "rule_text_excerpt": (rule_text[:120] + "…") if len(rule_text) > 120 else rule_text,
        "rule_text_char_len": len(rule_text),
        # 明确可观测：审核主干为多模态联合前向，不是「只扫字幕」
        "multimodal": {
            "core_zh": (
                "本次分类 logits 由 AM3 对 text / image / audio 三路 512 维特征在同一前向中联合计算；"
                "图像关键帧与梅尔谱音频与 BERT 文本一并进入融合网络，非仅凭语音转写定类。"
            ),
            "branches": [
                {"key": "text", "zh": "文本支路（BERT→512）", "l2_norm": round(_vec_l2(t), 4)},
                {"key": "image", "zh": "图像支路（RoI 帧→512）", "l2_norm": round(_vec_l2(i), 4)},
                {"key": "audio", "zh": "音频支路（梅尔谱→512）", "l2_norm": round(_vec_l2(a), 4)},
            ],
            "post_hoc_zh": (
                "NLI 文本辅助与审核规则库仅在 AM3 的 softmax 概率之后起作用，用于校准与业务阈值，不替代三模态融合主干。"
            ),
        },
    }

    cal = calibration or {}
    infer_cal: dict = {}

    if kind == "strong":
        bd = int(getattr(model, "blip_dim", 0))
        b, blip_info = _load_blip_tensor(blip_cache_dir, video_id, bd, device, t.dtype)
        logits = model(t, i, a, b)
        fusion_meta["description_zh"] = (
            "模型层：AM3 Strong 对 text / image / audio 三路 512 维特征联合前向，并拼接 BLIP 侧车向量；"
            "非单模态文本分类。业务层规则库与 NLI 后验仅在概率层校准。"
        )
        fusion_meta["blip"] = {
            "branch": "sidecar_fusion",
            "dim": bd,
            **blip_info,
            "active": bool(blip_info.get("cache_hit")),
        }
        if bd > 0 and not blip_info.get("cache_hit"):
            fusion_meta["blip"]["warning_zh"] = (
                "未命中 BLIP 缓存：侧车为零向量，与训练时使用真实 BLIP 向量不一致，分类可能偏移。"
                "请在项目根执行 `python -m preprocessing.cache_blip_manifest`（或指定 manifest/blip-dir），"
                "并设置环境变量 AUDIT_BLIP_CACHE_DIR 指向缓存目录；或改用 AUDIT_MODEL_KIND=lite。"
            )
            bonus = float(cal.get("blip_miss_safe_logit_bonus") or 0.0)
            if bonus != 0.0:
                logits = logits.clone()
                logits[0, 0] = logits[0, 0] + bonus
                infer_cal["blip_miss_safe_logit_bonus"] = bonus
    else:
        logits = model.forward_logits(t, i, a)
        fusion_meta["description_zh"] = (
            "模型层：AM3 Lite 对 BERT 文本、RoI 关键帧、梅尔谱音频三路 512 维特征非对称联合融合；"
            "分类 logits 由三模态共同决定。BLIP 未接时业务规则库仍可做后验关键词与场景推演。"
        )
        fusion_meta["blip"] = {
            "branch": "not_in_checkpoint",
            "used": False,
            "note_zh": "当前为 lite 权重，不包含 BLIP 向量输入；若需 BLIP+AM3 请训练/部署 strong 并配置缓存。",
        }

    temp = float(cal.get("softmax_temperature") or 1.0)
    if temp > 1e-6 and abs(temp - 1.0) > 1e-6:
        logits = logits / temp
        infer_cal["softmax_temperature"] = temp
    if infer_cal:
        fusion_meta["inference_calibration"] = infer_cal

    probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().tolist()
    return probs, logits.squeeze(0).cpu().tolist(), fusion_meta
