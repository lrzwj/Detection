"""
统一风险标签展示：
- 主模型五类（0～4）来自 AM3 softmax；
- 扩展类（>=5）由规则层场景分数 + 模型概率推演，不新增训练分类头。
"""

from __future__ import annotations

from typing import Any, cast

# 与 label_mapping.yaml 的 0～4 主类一致；其余为业务扩展展示类（推演）。
UNIFIED_EXT: list[tuple[int, str, str, str]] = [
    (0, "safe", "正常合规", "model"),
    (1, "violence", "暴力血腥", "model"),
    (2, "adult_sensitive", "成人敏感", "model"),
    (3, "harmful", "有害内容", "model"),
    (4, "suicide_self_harm", "自杀自残", "model"),
    (5, "disinformation", "虚假信息", "derived"),
    (6, "political_sensitive", "政治敏感", "derived"),
    (7, "hate", "仇恨言论", "derived"),
    (8, "ad_spam", "广告引流", "derived"),
    (9, "infringement", "侵权盗版", "derived"),
    (10, "illegal_act", "违法活动", "derived"),
]

# AM3 五类
UNIFIED_FIVE: list[tuple[int, str, str]] = [
    (0, "safe", "正常合规"),
    (1, "violence", "暴力血腥"),
    (2, "adult_sensitive", "成人敏感"),
    (3, "harmful", "有害内容"),
    (4, "suicide_self_harm", "自杀自残"),
]


def _p5(probs: list[float]) -> list[float]:
    p = [max(0.0, min(1.0, float(x))) for x in probs[:5]]
    while len(p) < 5:
        p.append(0.0)
    return p


# 模型五类：仅当达到绝对阈且相对 top 足够强时才展示条形图（减少 softmax 漏温带来的误导并列）
_MODEL_SHOW_ABS = 0.18
_MODEL_SHOW_REL = 0.42
_DERIVED_SHOW_MIN = 0.17


def _model_percent_visible(p: list[float]) -> list[bool]:
    p = _p5(p)
    imax = int(max(range(5), key=lambda i: p[i]))
    top = p[imax]
    show = [False] * 5
    for i in range(5):
        if i == imax:
            show[i] = True
            continue
        if p[i] < _MODEL_SHOW_ABS:
            continue
        if p[i] >= top * _MODEL_SHOW_REL:
            show[i] = True
    # 主因是某一险类时，若「正常」仍较高，保留对照显示
    if imax != 0 and p[0] >= 0.22:
        show[0] = True
    return show


def _scenario_scores(daily: list[dict[str, Any]] | None) -> dict[str, float]:
    out: dict[str, float] = {}
    for s in daily or []:
        k = str(s.get("key") or "").strip()
        if not k:
            continue
        try:
            out[k] = float(s.get("score") or 0.0)
        except (TypeError, ValueError):
            out[k] = 0.0
    return out


def _derived_scores(p: list[float], sc: dict[str, float]) -> dict[int, float]:
    """
    由 AM3 五类 + 场景分数推演扩展类，不改变模型头。
    """
    rest = max(0.0, 1.0 - p[0])
    h_mix = sc.get("harmful_mixed", 0.0)
    pol = sc.get("political_sensitive", 0.0)
    ads = sc.get("ad_spam", 0.0)
    infr = sc.get("infringement", 0.0)
    ill = sc.get("illegal_hint", 0.0)
    minor = sc.get("minor_related", 0.0)
    adult_sc = sc.get("adult_sexual", 0.0)
    vio_sc = sc.get("violence_gore", 0.0)

    d5 = min(0.97, p[3] * 0.62 + h_mix * 0.34)  # 虚假信息
    d6 = min(0.97, p[3] * 0.30 + pol * 0.52 + h_mix * 0.08 + rest * 0.06)  # 政治敏感
    d7 = min(0.97, p[3] * 0.28 + p[1] * 0.14 + h_mix * 0.26)  # 仇恨
    d8 = min(0.97, ads * 0.54 + h_mix * 0.26 + adult_sc * 0.10 + rest * 0.06)  # 广告引流
    d9 = min(0.97, infr * 0.52 + p[3] * 0.18 + rest * 0.16 + minor * 0.08)  # 侵权盗版
    d10 = min(0.97, ill * 0.86 + p[3] * 0.16)  # 违法活动
    return {5: d5, 6: d6, 7: d7, 8: d8, 9: d9, 10: d10}


def build_friendly_categories(
    probs: list[float],
    *,
    daily_scenarios: list[dict[str, Any]] | None = None,
    hit_labels: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    p = _p5(probs)
    mvis = _model_percent_visible(p)
    sc = _scenario_scores(daily_scenarios)
    der = _derived_scores(p, sc)
    del hit_labels

    rows: list[dict[str, str | float | int | bool | None]] = []
    for uid, key, zh, kind in UNIFIED_EXT:
        if kind == "model":
            if mvis[uid]:
                pct: float | None = round(p[uid] * 100, 1)
                muted = False
            else:
                pct = None
                muted = True
        else:
            dv = float(der.get(uid, 0.0))
            if dv >= _DERIVED_SHOW_MIN:
                pct = round(dv * 100, 1)
                muted = False
            else:
                pct = None
                muted = True
        rows.append(
            {
                "id": uid,
                "key": key,
                "title": zh,
                "percent": pct,
                "muted": muted,
                "kind": kind,
            }
        )
    return cast(list[dict[str, Any]], rows)


def merge_hit_labels(
    probs: list[float],
    ruled: dict[str, Any],
    *,
    derived_min_prob: float = 0.14,
) -> list[dict[str, Any]]:
    p = _p5(probs)
    sc = _scenario_scores(ruled.get("daily_scenarios"))
    der = _derived_scores(p, sc)

    hits: list[dict[str, Any]] = []
    for x in ruled.get("model_hit_labels") or []:
        if not isinstance(x, dict):
            continue
        try:
            hid = int(x.get("id", -1))
        except (TypeError, ValueError):
            continue
        if 0 <= hid <= 4:
            hits.append(dict(x))

    for uid, prob in sorted(der.items(), key=lambda kv: -kv[1]):
        if prob < derived_min_prob:
            continue
        zh = {
            5: "虚假信息",
            6: "政治敏感",
            7: "仇恨言论",
            8: "广告引流",
            9: "侵权盗版",
            10: "违法活动",
        }.get(uid, f"扩展类{uid}")
        hits.append({"id": uid, "zh": zh, "prob": round(float(prob), 4), "kind": "derived"})

    seen: set[int] = set()
    uniq: list[dict[str, Any]] = []
    for h in sorted(hits, key=lambda z: -float(z.get("prob") or 0.0)):
        hid = int(h.get("id", -1))
        if hid in seen:
            continue
        seen.add(hid)
        uniq.append(h)
    return uniq
