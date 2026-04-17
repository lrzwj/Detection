"""
从审核日志导出「人工复核样本池」JSONL，不触发训练。

用途：
- 沉淀 active learning 候选集（need_human_review / 低置信 / 扩展标签命中）；
- 供后续人工标注、再训练前筛样。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _iter_logs(path: Path):
    if not path.is_file():
        return
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                yield obj


def main() -> int:
    ap = argparse.ArgumentParser(description="导出人工复核候选池（JSONL）")
    ap.add_argument("--audit-log-jsonl", required=True, help="审核日志 JSONL 文件")
    ap.add_argument("--out", required=True, help="输出 JSONL")
    ap.add_argument("--max-items", type=int, default=5000)
    ap.add_argument("--max-confidence", type=float, default=0.62, help="主类置信度上限，越低越偏难例")
    args = ap.parse_args()

    src = Path(args.audit_log_jsonl).resolve()
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    kept = 0
    with out.open("w", encoding="utf-8") as wf:
        for row in _iter_logs(src):
            conf = float(row.get("confidence") or 0.0)
            need = bool(row.get("need_human_review"))
            hit_labels = row.get("hit_labels") or []
            has_derived = any(int((x or {}).get("id", -1)) > 4 for x in hit_labels if isinstance(x, dict))
            if not (need or conf <= args.max_confidence or has_derived):
                continue
            rec = {
                "feature_pt": row.get("feature_pt"),
                "video_rel_path": row.get("video_rel_path"),
                "video_id": row.get("video_id"),
                "predicted_id": row.get("predicted_id"),
                "predicted_zh": row.get("predicted_zh"),
                "confidence": conf,
                "need_human_review": need,
                "hit_labels": hit_labels,
                "source": "audit_log_pool",
            }
            wf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            kept += 1
            if kept >= int(args.max_items):
                break
    print(json.dumps({"ok": True, "kept": kept, "out": str(out)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
