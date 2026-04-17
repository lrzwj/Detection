"""
可选 DeepSeek（OpenAI 兼容 Chat Completions）文本辅助：在 AM3 + YAML 规则之前，仅补充「关键词线索」拼进 auxiliary_text，
让 keyword_boosts / daily_scenarios 有机会命中同义表述；不直接改写 softmax，失败则完全回退为原逻辑。

环境变量（或在 Flask Config 中同名大写键）：
  AUDIT_DEEPSEEK_ENABLED=1
  DEEPSEEK_API_KEY=sk-...
  DEEPSEEK_API_BASE=https://api.deepseek.com   （默认）
  DEEPSEEK_MODEL=deepseek-chat
  AUDIT_DEEPSEEK_TIMEOUT_SEC=12
  AUDIT_DEEPSEEK_MIN_CHARS=15
  AUDIT_DEEPSEEK_MAX_CHARS=3800
  AUDIT_DEEPSEEK_IN_BATCH=0   批量接口默认不调 API，避免爆配额
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from typing import Any


def _cfg_get(cfg: dict[str, Any], key: str, default: Any) -> Any:
    v = cfg.get(key)
    if v is None or v == "":
        v = cfg.get(key.upper())
    return default if v is None or v == "" else v


def _extract_json_object(text: str) -> dict[str, Any] | None:
    t = (text or "").strip()
    if not t:
        return None
    t = re.sub(r"^```(?:json)?\s*", "", t, flags=re.IGNORECASE)
    t = re.sub(r"\s*```\s*$", "", t)
    try:
        obj = json.loads(t)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        pass
    i, j = t.find("{"), t.rfind("}")
    if i >= 0 and j > i:
        try:
            obj = json.loads(t[i : j + 1])
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            return None
    return None


def _call_chat_api(
    *,
    api_base: str,
    api_key: str,
    model: str,
    user_content: str,
    timeout_sec: float,
) -> tuple[str | None, str | None]:
    url = f"{api_base.rstrip('/')}/v1/chat/completions"
    body = json.dumps(
        {
            "model": model,
            "messages": [
                {
                    "role": "system",
                    "content": "你只输出合法 JSON 对象，不要 markdown，不要解释。",
                },
                {"role": "user", "content": user_content},
            ],
            "temperature": 0.15,
            "max_tokens": 400,
        },
        ensure_ascii=False,
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as e:
        try:
            detail = e.read().decode("utf-8", errors="replace")[:400]
        except OSError:
            detail = str(e)
        return None, f"http {e.code}: {detail}"
    except urllib.error.URLError as e:
        return None, f"network: {e.reason!s}"
    except TimeoutError:
        return None, "timeout"
    except OSError as e:
        return None, str(e)[:200]

    try:
        blob = json.loads(raw)
        choices = blob.get("choices") or []
        if not choices:
            return None, "empty choices"
        msg = choices[0].get("message") or {}
        content = msg.get("content")
        if isinstance(content, str):
            return content, None
        return None, "no content"
    except (json.JSONDecodeError, TypeError, IndexError) as e:
        return None, f"parse: {e}"


def merge_aux_with_deepseek(
    aux: str,
    cfg: dict[str, Any],
    *,
    for_batch: bool = False,
    client_disable: bool = False,
) -> tuple[str, dict[str, Any]]:
    """
    返回 (供 apply_rules 使用的 auxiliary_text, 元信息 dict)。
    client_disable：请求体 use_deepseek=false 时由路由传入。
    """
    meta: dict[str, Any] = {
        "provider": "deepseek",
        "used": False,
    }
    enabled = bool(_cfg_get(cfg, "AUDIT_DEEPSEEK_ENABLED", False))
    api_key = str(_cfg_get(cfg, "DEEPSEEK_API_KEY", "sk-a2dee0d31f9a4aae81d4ad349afce53d") or "").strip()
    if client_disable:
        meta["skipped"] = "client"
        return (aux or "").strip(), meta
    if not enabled:
        meta["skipped"] = "disabled"
        return (aux or "").strip(), meta
    if not api_key:
        meta["skipped"] = "no_api_key"
        return (aux or "").strip(), meta
    if for_batch and not bool(_cfg_get(cfg, "AUDIT_DEEPSEEK_IN_BATCH", False)):
        meta["skipped"] = "batch_off"
        return (aux or "").strip(), meta

    text = (aux or "").strip()
    min_c = int(_cfg_get(cfg, "AUDIT_DEEPSEEK_MIN_CHARS", 15))
    max_c = int(_cfg_get(cfg, "AUDIT_DEEPSEEK_MAX_CHARS", 3800))
    if len(text) < min_c:
        meta["skipped"] = "short_text"
        return text, meta
    if len(text) > max_c:
        text = text[:max_c]

    api_base = str(_cfg_get(cfg, "DEEPSEEK_API_BASE", "https://api.deepseek.com") or "https://api.deepseek.com")
    model = str(_cfg_get(cfg, "DEEPSEEK_MODEL", "deepseek-chat") or "deepseek-chat")
    timeout_sec = float(_cfg_get(cfg, "AUDIT_DEEPSEEK_TIMEOUT_SEC", 12.0))

    prompt = (
        "你是内容安全辅助分析（仅协助关键词召回，最终判定由下游模型与规则完成）。\n"
        "请阅读下列从视频/音频转写或 OCR 得到的文本片段，输出**仅一个** JSON 对象，字段：\n"
        '  "keywords_risk": 字符串数组，列出可能涉及违规的**简短词或短语**（中文为主，最多 12 条，每条不超过 14 字）；\n'
        '  "summary": 不超过 70 字的客观内容摘要；\n'
        '  "risk_level": 字符串，仅允许 "low" | "medium" | "high" 之一（表示文本侧粗粒度风险感）。\n'
        "若无风险线索，keywords_risk 用 []，summary 可简述主题，risk_level 用 low。\n"
        "不要输出 markdown 代码块，不要输出 JSON 以外的任何字符。\n\n"
        f"文本：\n{text}"
    )

    t0 = time.monotonic()
    content, err = _call_chat_api(
        api_base=api_base,
        api_key=api_key,
        model=model,
        user_content=prompt,
        timeout_sec=timeout_sec,
    )
    meta["latency_ms"] = round((time.monotonic() - t0) * 1000, 1)
    if err:
        meta["error"] = err
        meta["skipped"] = "api_error"
        return (aux or "").strip(), meta

    obj = _extract_json_object(content or "")
    if not obj:
        meta["error"] = "bad_json"
        meta["skipped"] = "parse_error"
        return (aux or "").strip(), meta

    kws = obj.get("keywords_risk")
    if not isinstance(kws, list):
        kws = []
    flat: list[str] = []
    for x in kws[:12]:
        if isinstance(x, str):
            s = x.strip()
            if s and len(s) <= 20:
                flat.append(s)
    summary = obj.get("summary")
    summary_s = summary.strip()[:120] if isinstance(summary, str) else ""
    rl = obj.get("risk_level")
    rl_s = rl if isinstance(rl, str) and rl in ("low", "medium", "high") else "low"

    meta["used"] = True
    meta["summary"] = summary_s
    meta["risk_level"] = rl_s
    meta["keywords_added"] = flat

    if not flat:
        return (aux or "").strip(), meta

    # 拼进辅助文本，使 YAML 中 substring 规则可命中；不直接改概率
    suffix = " ".join(flat)
    merged = f"{(aux or '').strip()}\n[deepseek_keywords] {suffix}".strip()
    return merged, meta
