"""
多语言零样本 NLI 文本辅助：在 ASR/OCR 文本可用时，与 AM3 五类概率做加权融合，减轻纯视觉误判。

依赖：pip install transformers（首次启用会从 HuggingFace 拉取小模型，需网络）。
环境变量：AUDIT_TEXT_AUX_ENABLED=1 开启；AUDIT_TEXT_AUX_WEIGHT=0.35 为辅助权重。
"""

from __future__ import annotations

import threading
from typing import Any

_PIPE = None
_PIPE_LOCK = threading.RLock()

# 与 AM3 五类顺序对齐：safe, violence, adult, harmful, suicide
LABELS_ZH = [
    "正常日常内容",
    "暴力或血腥内容",
    "成人色情或低俗内容",
    "虚假谣言或一般有害信息",
    "自杀自残或心理危机相关内容",
]


def _get_pipeline(device_index: int):
    global _PIPE
    with _PIPE_LOCK:
        if _PIPE is None:
            from transformers import pipeline

            _PIPE = pipeline(
                "zero-shot-classification",
                model="MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli",
                device=device_index,
            )
        return _PIPE


def infer_aux_probs_from_text(text: str, device_str: str) -> list[float] | None:
    text = (text or "").strip()
    if len(text) < 4:
        return None
    device_index = 0 if (device_str or "").lower().startswith("cuda") else -1
    pipe = _get_pipeline(device_index)
    text = text[:2500]
    out = pipe(text, candidate_labels=list(LABELS_ZH), multi_label=False)
    by_label = dict(zip(out["labels"], out["scores"]))
    scores = [float(by_label.get(lab, 0.0)) for lab in LABELS_ZH]
    tot = sum(scores) or 1.0
    return [s / tot for s in scores]


def blend_am3_with_text_aux(
    am3_probs: list[float],
    raw_text: str,
    weight: float,
    device_str: str,
) -> tuple[list[float], dict[str, Any]]:
    """返回 (融合后 probs, 元信息)。失败或未启用时返回原 probs。"""
    meta: dict[str, Any] = {"used": False}
    w = float(weight)
    if w <= 0:
        return [float(x) for x in am3_probs], meta
    try:
        aux = infer_aux_probs_from_text(raw_text, device_str)
    except Exception as ex:  # noqa: BLE001
        meta["error"] = str(ex)[:240]
        return [float(x) for x in am3_probs], meta
    if aux is None:
        meta["skip"] = "no_or_short_text"
        return [float(x) for x in am3_probs], meta
    w0 = min(0.55, max(0.0, w))
    am3 = [float(x) for x in am3_probs[:5]]
    while len(am3) < 5:
        am3.append(0.0)
    text = (raw_text or "").strip()
    # 文本越长，略提高 NLI 辅助占比；AM3 高置信但与「安全」辅助矛盾时再小幅加曲
    len_boost = min(0.14, 0.14 * min(1.0, len(text) / 480.0))
    w_eff = min(0.6, w0 + len_boost)
    top_i = max(range(5), key=lambda i: am3[i])
    top_v = am3[top_i]
    if aux[0] >= 0.4 and top_i != 0 and top_v < 0.64:
        w_eff = min(0.62, w_eff + 0.09)
    blended = [w_eff * aux[i] + (1.0 - w_eff) * am3[i] for i in range(5)]
    s = sum(blended) or 1.0
    blended = [x / s for x in blended]
    meta = {
        "used": True,
        "weight_base": round(w0, 4),
        "weight_effective": round(w_eff, 4),
        "aux_probs": [round(x, 4) for x in aux],
        "am3_probs": [round(x, 4) for x in am3],
    }
    return blended, meta
