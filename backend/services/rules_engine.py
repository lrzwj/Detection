"""加载 audit_rules.yaml，对 softmax 概率做规则层后处理。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_rules(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"version": 0, "classes": [], "ambiguous_margin": 0.1}
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def apply_runtime_rule_overrides(rules: dict[str, Any], overrides: dict[str, Any] | None) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    运行时阈值微调（不改 yaml 文件）：
    - ambiguous_margin
    - daily_scenario_min_score
    - min_confidence_delta（对各类 min_confidence 同步平移）
    """
    r = dict(rules or {})
    applied: dict[str, Any] = {}
    if not isinstance(overrides, dict):
        return r, applied

    if "ambiguous_margin" in overrides:
        try:
            v = float(overrides["ambiguous_margin"])
            r["ambiguous_margin"] = max(0.01, min(0.5, v))
            applied["ambiguous_margin"] = r["ambiguous_margin"]
        except (TypeError, ValueError):
            pass
    if "daily_scenario_min_score" in overrides:
        try:
            v = float(overrides["daily_scenario_min_score"])
            r["daily_scenario_min_score"] = max(0.0, min(0.7, v))
            applied["daily_scenario_min_score"] = r["daily_scenario_min_score"]
        except (TypeError, ValueError):
            pass
    if "min_confidence_delta" in overrides:
        try:
            d = float(overrides["min_confidence_delta"])
            classes = []
            for c in r.get("classes") or []:
                cc = dict(c)
                base = float(cc.get("min_confidence") or 0.35)
                cc["min_confidence"] = max(0.05, min(0.95, base + d))
                classes.append(cc)
            if classes:
                r["classes"] = classes
                applied["min_confidence_delta"] = d
        except (TypeError, ValueError):
            pass
    return r, applied


def _apply_keyword_boosts(
    probs: list[float],
    rules: dict[str, Any],
    auxiliary_text: str,
) -> tuple[list[float], list[dict[str, Any]]]:
    """对 auxiliary_text 命中 keyword_boosts 的类别做概率加成后归一化；无文本或无命中则原样返回。"""
    aux = (auxiliary_text or "").strip()
    if not aux:
        return probs, []
    hits: list[dict[str, Any]] = []
    adj = list(probs)
    for kb in rules.get("keyword_boosts") or []:
        keywords = kb.get("keywords") or []
        if not keywords:
            continue
        matched = [k for k in keywords if k in aux]
        if not matched:
            continue
        lid = int(kb["label_id"])
        add = float(kb.get("add_confidence", 0.12))
        if 0 <= lid < len(adj):
            adj[lid] += add
            hits.append({"label_id": lid, "matched_keywords": matched[:12], "add_confidence": add})
    if not hits:
        return probs, []
    s = sum(max(0.0, float(p)) for p in adj)
    if s <= 1e-12:
        return probs, []
    adj = [max(0.0, float(p)) / s for p in adj]
    return adj, hits


def _lexical_dampen_violence(
    effective: list[float],
    auxiliary_text: str,
    rules: dict[str, Any],
    keyword_hits: list[dict[str, Any]],
) -> tuple[list[float], bool]:
    """
    有足够 ASR/OCR 文本、且未命中暴力类 keyword_boost、正文中也无暴力相关字面时，
    对 violence(id=1) 概率略降权并再归一化，减轻「画面误判但台词正常」的假阳性。
    """
    ic = rules.get("inference_calibration") or {}
    if not ic.get("enable_violence_lexical_dampen", True):
        return effective, False
    if any(int(h.get("label_id", -1)) == 1 for h in keyword_hits):
        return effective, False
    factor = float(ic.get("violence_dampen_factor") or 0.86)
    min_chars = int(ic.get("min_aux_chars_for_violence_dampen") or 20)
    cues = ic.get("violence_lexical_cues") or []
    aux = (auxiliary_text or "").strip()
    if len(aux) < min_chars:
        return effective, False
    if len(effective) < 2:
        return effective, False
    if not any(isinstance(c, str) and c and c in aux for c in cues):
        adj = list(effective)
        adj[1] = max(0.0, float(adj[1]) * factor)
        s = sum(max(0.0, float(p)) for p in adj) or 1.0
        adj = [max(0.0, float(p)) / s for p in adj]
        return adj, True
    return effective, False


def build_daily_scenarios(
    model_probs: list[float],
    rules: dict[str, Any],
    auxiliary_text: str | None,
) -> list[dict[str, Any]]:
    """
    按架构图中「审核规则库 / 违规类型匹配」思路，在 5 类模型输出之上推演日常违规场景覆盖度。
    使用 prob_mix 与五类概率做点积，可选关键词加分；非独立分类头，仅供展示与人工复核参考。
    """
    p = [max(0.0, float(x)) for x in model_probs[:5]]
    while len(p) < 5:
        p.append(0.0)
    aux = (auxiliary_text or "").strip()
    raw_sc = rules.get("daily_scenarios") or []
    min_score = float(rules.get("daily_scenario_min_score") or 0.045)
    max_n = int(rules.get("daily_scenario_max_items") or 14)
    out: list[dict[str, Any]] = []

    for row in raw_sc:
        key = str(row.get("key") or "").strip()
        zh = str(row.get("zh") or key).strip()
        if not key:
            continue
        mix = row.get("prob_mix") or []
        try:
            w = [float(x) for x in mix[:5]]
        except (TypeError, ValueError):
            w = []
        while len(w) < 5:
            w.append(0.0)
        score = sum(pi * wi for pi, wi in zip(p, w))
        kws = row.get("keywords") or []
        matched_kw: list[str] = []
        if aux and kws:
            matched_kw = [k for k in kws if isinstance(k, str) and k in aux][:16]
            if matched_kw:
                score += float(row.get("keyword_bonus") or 0.1)
        score = min(0.97, max(0.0, score))
        if score < min_score:
            continue
        out.append(
            {
                "key": key,
                "zh": zh,
                "severity": str(row.get("severity") or "medium"),
                "score": round(score, 4),
                "percent": round(score * 100, 1),
                "matched_keywords": matched_kw,
            }
        )

    out.sort(key=lambda x: -float(x["score"]))
    return out[:max_n]


def apply_rules(
    probs: list[float],
    rules: dict[str, Any],
    *,
    auxiliary_text: str | None = None,
    runtime_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    probs: 模型 softmax，与 classes.id 顺序一致（按 id 升序 0..C-1）
    auxiliary_text: 特征侧车 ASR/OCR 等文本，用于 keyword_boosts（可为空）

    若有关键词命中，先用加成后的概率做阈值与 margin 判定；API 仍应单独返回原始 probs 便于对照。
    """
    rules_eff, applied_overrides = apply_runtime_rule_overrides(rules, runtime_overrides)
    classes = sorted(rules_eff.get("classes") or [], key=lambda x: int(x["id"]))
    margin = float(rules_eff.get("ambiguous_margin") or 0.1)

    base = [float(p) for p in probs]
    effective, keyword_hits = _apply_keyword_boosts(base, rules_eff, auxiliary_text or "")
    effective, lexical_violence_dampen = _lexical_dampen_violence(
        effective, auxiliary_text or "", rules_eff, keyword_hits
    )
    model_top = max(range(len(base)), key=lambda i: base[i]) if base else 0

    indexed = [(i, float(p)) for i, p in enumerate(effective)]
    indexed.sort(key=lambda x: -x[1])
    top_i, top_p = indexed[0]
    second_p = indexed[1][1] if len(indexed) > 1 else 0.0

    meta_by_id = {int(c["id"]): c for c in classes}
    min_conf = float(meta_by_id.get(top_i, {}).get("min_confidence") or 0.35)
    passed = top_p >= min_conf and (top_p - second_p) >= margin
    need_review = not passed

    zh = meta_by_id.get(top_i, {}).get("zh", f"class_{top_i}")
    severity = meta_by_id.get(top_i, {}).get("severity", "medium")

    out: dict[str, Any] = {
        "predicted_id": top_i,
        "predicted_zh": zh,
        "confidence": top_p,
        "second_confidence": second_p,
        "passed_threshold": top_p >= min_conf,
        "passed_margin": (top_p - second_p) >= margin,
        "need_human_review": need_review,
        "severity": severity,
        "min_confidence_used": min_conf,
        "ambiguous_margin_used": margin,
        "keyword_hits": keyword_hits,
        "model_top_id": model_top,
        "used_rule_adjusted_probs": bool(keyword_hits) or lexical_violence_dampen,
        "lexical_violence_dampen": lexical_violence_dampen,
        "rule_overrides_applied": applied_overrides,
    }
    if keyword_hits or lexical_violence_dampen:
        out["effective_probs"] = effective
    out["daily_scenarios"] = build_daily_scenarios(base, rules_eff, auxiliary_text)

    # 多标签：除「正常」外，仅主因 + 相对主因足够强的次因（避免 softmax 漏温下暴力/成人等并列都像主命中）
    _HIT_REL = 0.72
    _HIT_ABS2 = 0.24
    model_hit_labels: list[dict[str, Any]] = []
    for c in classes:
        cid = int(c["id"])
        if cid <= 0 or cid >= len(effective):
            continue
        mc = float(c.get("min_confidence") or 0.4)
        pe = float(effective[cid])
        if pe < mc:
            continue
        if cid != top_i:
            if pe < top_p * _HIT_REL or pe < _HIT_ABS2:
                continue
        model_hit_labels.append(
            {
                "id": cid,
                "zh": str(c.get("zh") or c.get("name") or f"class_{cid}"),
                "prob": round(pe, 4),
                "kind": "model",
            }
        )
    model_hit_labels.sort(key=lambda x: -float(x["prob"]))
    out["model_hit_labels"] = model_hit_labels
    out["rule_strata"] = {
        "recall": [h["id"] for h in model_hit_labels if float(h.get("prob") or 0.0) >= 0.24],
        "precision": [h["id"] for h in model_hit_labels if float(h.get("prob") or 0.0) >= 0.36],
    }
    out["evidence_chain"] = {
        "model_top": {"id": int(top_i), "zh": str(zh), "confidence": round(float(top_p), 4)},
        "keyword_hits": keyword_hits,
        "lexical_violence_dampen": bool(lexical_violence_dampen),
        "daily_scenarios_top": [
            {
                "key": str(s.get("key") or ""),
                "zh": str(s.get("zh") or ""),
                "score": float(s.get("score") or 0.0),
                "matched_keywords": s.get("matched_keywords") or [],
            }
            for s in (out.get("daily_scenarios") or [])[:4]
        ],
    }

    return out
