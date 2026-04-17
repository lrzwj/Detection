#!/usr/bin/env python3
"""
一次性汇总：训练报告、manifest 标签分布、MetaHarm 视频粗计数、processed manifest 异常标签。
用法: python scripts/system_metrics_report.py
输出: stdout JSON（便于存档对比）
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
# 低于该总数的 AM3 类在报告中提示补样本（先靠 video/ 全库，再指向 MetaHarm 子目录）
MIN_SUGGEST_PER_CLASS = 80


def _load_am3_reports() -> dict:
    out: dict[str, object] = {}
    for rel in (
        "data/train_ready_v2/am3_v2/am3_report.json",
        "data/train_ready_v3/am3_v3/am3_report.json",
    ):
        p = ROOT / rel
        if not p.is_file():
            continue
        try:
            out[rel] = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            out[rel] = {"error": "read_fail"}
    return out


def _manifest_label_counts(path: Path) -> dict[str, object]:
    if not path.is_file():
        return {"error": "missing", "path": str(path)}
    c: Counter[int] = Counter()
    n_err = 0
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            o = json.loads(line)
        except json.JSONDecodeError:
            n_err += 1
            continue
        if o.get("error") or "label_id" not in o:
            continue
        try:
            c[int(o["label_id"])] += 1
        except (TypeError, ValueError):
            n_err += 1
    return {
        "path": str(path.relative_to(ROOT)).replace("\\", "/"),
        "total_valid": sum(c.values()),
        "by_id": {str(k): v for k, v in sorted(c.items())},
        "json_errors": n_err,
        "non_am3_ids": [k for k in sorted(c.keys()) if k < 0 or k > 4],
    }


def _metaharm_video_counts() -> dict[str, int]:
    out: dict[str, int] = {}
    max_b = 100 * 1024 * 1024
    for rel, key in (
        ("video/00_safe/MetaHarm", "metaharm_safe_mp4_under100mb"),
        ("video/01_violence/MetaHarm", "metaharm_violence_mp4_under100mb"),
        ("video/02_adult_sensitive/MetaHarm", "metaharm_adult_mp4_under100mb"),
        ("video/03_harmful/MetaHarm", "metaharm_harmful_mp4_under100mb"),
    ):
        d = ROOT / rel
        n = 0
        if d.is_dir():
            for p in d.rglob("*"):
                if not p.is_file():
                    continue
                if p.suffix.lower() not in (".mp4", ".webm", ".mkv"):
                    continue
                try:
                    sz = p.stat().st_size
                except OSError:
                    continue
                if 1024 < sz <= max_b:
                    n += 1
        out[key] = n
    return out


def _default_model_path() -> str:
    p = ROOT / "data/train_ready_v2/am3_v2/am3_best.pt"
    return str(p) if p.is_file() else ""


def _video_folder_am3_inventory() -> dict[str, object]:
    """按 label_mapping.yaml 的 path_rules 统计 video/ 下视频条数；并单独统计各 AM3 类下 MetaHarm 子目录。"""
    from preprocessing.labels import load_label_config, path_to_unified_id

    vroot = ROOT / "video"
    cfg_path = ROOT / "preprocessing" / "config" / "label_mapping.yaml"
    if not vroot.is_dir():
        return {"error": "video 目录不存在", "path": str(vroot)}
    try:
        cfg = load_label_config(cfg_path)
    except OSError:
        return {"error": "无法读取 label_mapping.yaml", "path": str(cfg_path)}

    by_id: Counter[int] = Counter()
    metaharm_by_id: Counter[int] = Counter()
    for p in vroot.rglob("*"):
        if not p.is_file() or p.suffix.lower() not in VIDEO_EXTS:
            continue
        try:
            rel = p.resolve().relative_to(vroot.resolve())
        except ValueError:
            continue
        parts = rel.parts
        if ".git" in parts:
            continue
        lid, _ = path_to_unified_id(p, vroot, cfg)
        if lid < 0 or lid > 4:
            continue
        by_id[lid] += 1
        if "MetaHarm" in parts:
            metaharm_by_id[lid] += 1

    id_zh = {0: "正常合规", 1: "暴力血腥", 2: "成人敏感", 3: "有害内容", 4: "自杀自残"}
    shortfall: list[dict[str, object]] = []
    for lid in range(5):
        total = int(by_id.get(lid, 0))
        mh = int(metaharm_by_id.get(lid, 0))
        rest = total - mh
        if total < MIN_SUGGEST_PER_CLASS:
            if rest > 0:
                hint = (
                    f"video/ 下该类仅 {total} 条（其中 MetaHarm {mh} 条）；"
                    f"请先补全 video/ 下标准目录，不足时再向 video/{_folder_hint(lid)}/MetaHarm/ 下载 MetaHarm。"
                )
            else:
                hint = (
                    f"video/ 下该类仅 {total} 条；优先在 video/{_folder_hint(lid)}/ 放入样本，"
                    f"仍不足时使用 MetaHarm 下载脚本补至 video/{_folder_hint(lid)}/MetaHarm/。"
                )
            shortfall.append(
                {
                    "label_id": lid,
                    "zh": id_zh[lid],
                    "total_under_video": total,
                    "metaharm_under_video": mh,
                    "non_metaharm": rest,
                    "hint_zh": hint,
                }
            )

    return {
        "video_root": str(vroot),
        "min_suggest_threshold": MIN_SUGGEST_PER_CLASS,
        "am3_by_label_id": {str(k): v for k, v in sorted(by_id.items())},
        "total_video_files": sum(by_id.values()),
        "metaharm_by_label_id": {str(k): v for k, v in sorted(metaharm_by_id.items())},
        "shortfall": shortfall,
    }


def _folder_hint(lid: int) -> str:
    return {
        0: "00_safe",
        1: "01_violence",
        2: "02_adult_sensitive",
        3: "03_harmful",
        4: "04_suicide_self_harm",
    }.get(lid, "0x_*")


def _feature_pt_sample_exists() -> dict[str, object]:
    feat_dir = ROOT / "data/processed/features"
    if not feat_dir.is_dir():
        return {"dir": str(feat_dir), "count": 0, "note": "目录不存在或为空"}
    pts = list(feat_dir.glob("*.pt"))
    return {"dir": str(feat_dir), "count": len(pts), "sample": pts[0].name if pts else None}


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except (OSError, ValueError):
            pass
    rep = {
        "project_root": str(ROOT),
        "am3_reports": _load_am3_reports(),
        "manifest_train_ready_v3": _manifest_label_counts(ROOT / "data/train_ready_v3/manifest_train_ready.jsonl"),
        "manifest_processed": _manifest_label_counts(ROOT / "data/processed/manifest.jsonl"),
        "manifest_asr_dedup_clean": _manifest_label_counts(ROOT / "data/processed_asr_dedup/manifest_clean.jsonl"),
        "metaharm_downloads": _metaharm_video_counts(),
        "video_folder_inventory": _video_folder_am3_inventory(),
        "inference_default_ckpt": _default_model_path(),
        "processed_features_dir": _feature_pt_sample_exists(),
        "recommendations_zh": [
            "标签体系统一为 AM3 五类（0～4）；未命中路径规则的视频在扫带时会标为 0，请尽量放入 00_safe～04_suicide_self_harm 目录。",
            "样本缺口以 video_folder_inventory 为准：先看 video/ 全库各类条数，低于阈值时按 shortfall 中 hint 补全；MetaHarm 仅作 video/0x_*/MetaHarm/ 的补充来源。",
            "训练指标以 am3_report 为准：默认 ckpt（train_ready_v2/am3_v2）test 约 59%、宏召回约 46%；类 2/3/4 仍偏弱。",
            "train_ready_v3 的 am3_report 显示类 3 在 test 上 F1=0，不宜作为默认权重；需核对数据与划分。",
            "历史 manifest 若含 label_id>4，应过滤或重扫流水线后再训练。",
        ],
    }
    print(json.dumps(rep, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
