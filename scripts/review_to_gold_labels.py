#!/usr/bin/env python3
"""
将人工复核结果转换为标准 gold_labels CSV（可直接并入 data/labeling）。

输入支持 JSONL / CSV，字段尽量兼容：
- video_rel_path 或 rel_path（必需其一）
- final_label_id 或 label_id（必需其一）
- final_label_name 或 label_name（可选）
- notes（可选）
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Iterable


def _iter_jsonl(path: Path) -> Iterable[dict]:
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


def _iter_csv(path: Path) -> Iterable[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        rd = csv.DictReader(f)
        for row in rd:
            yield {str(k): v for k, v in row.items()}


def _pick(obj: dict, keys: list[str]) -> str:
    for k in keys:
        v = obj.get(k)
        if v is None:
            continue
        s = str(v).strip()
        if s:
            return s
    return ""


def main() -> int:
    ap = argparse.ArgumentParser(description="复核结果转 gold_labels CSV")
    ap.add_argument("--input", required=True, help="输入 JSONL/CSV")
    ap.add_argument("--out", required=True, help="输出 CSV")
    ap.add_argument("--default-raw-label", default="人工复核")
    args = ap.parse_args()

    inp = Path(args.input).resolve()
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    if inp.suffix.lower() == ".csv":
        rows = _iter_csv(inp)
    else:
        rows = _iter_jsonl(inp)

    kept = 0
    seen: set[str] = set()
    with out.open("w", encoding="utf-8", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["rel_path", "label_id", "raw_label", "notes"])
        wr.writeheader()
        for o in rows:
            rel = _pick(o, ["video_rel_path", "rel_path", "path"])
            lid_s = _pick(o, ["final_label_id", "label_id"])
            if not rel or not lid_s:
                continue
            try:
                lid = int(float(lid_s))
            except (TypeError, ValueError):
                continue
            if not (0 <= lid <= 4):
                continue
            rel = rel.replace("\\", "/").lstrip("./")
            if rel in seen:
                continue
            seen.add(rel)
            raw = _pick(o, ["final_label_name", "label_name"]) or args.default_raw_label
            notes = _pick(o, ["notes", "comment", "reason"])
            wr.writerow(
                {
                    "rel_path": rel,
                    "label_id": lid,
                    "raw_label": raw,
                    "notes": notes,
                }
            )
            kept += 1
    print(json.dumps({"ok": True, "kept": kept, "out": str(out)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
