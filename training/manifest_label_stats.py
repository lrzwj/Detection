"""
统计 manifest / train.jsonl 等 jsonl 中的 label_id 分布，检查每类样本是否过少。

用法:
  python training/manifest_label_stats.py data/processed_asr_ocr_full/manifest_deduped.jsonl
  python training/manifest_label_stats.py data/processed_asr_dedup/train.jsonl --min-per-class 50
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def _iter_label_ids(path: Path) -> list[int]:
    out: list[int] = []
    text = path.read_text(encoding="utf-8", errors="ignore")
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            o = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "error" in o or "label_id" not in o:
            continue
        try:
            out.append(int(o["label_id"]))
        except (TypeError, ValueError):
            continue
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="jsonl 中 label_id 分布统计")
    ap.add_argument("jsonl", type=Path, nargs="+", help="manifest 或 train/val/test.jsonl")
    ap.add_argument(
        "--min-per-class",
        type=int,
        default=40,
        help="低于该数量的类别打印警告（经验值，非严格统计结论）",
    )
    args = ap.parse_args()

    total_by_file: list[tuple[str, int]] = []
    grand = Counter()
    for jp in args.jsonl:
        jp = jp.resolve()
        if not jp.is_file():
            print(f"[跳过] 不存在: {jp}")
            continue
        ids = _iter_label_ids(jp)
        total_by_file.append((str(jp), len(ids)))
        grand.update(ids)

    n = sum(grand.values())
    print(f"合计有效行: {n}  （按文件: {total_by_file}）\n")
    if n == 0:
        print("无有效 label_id 行。")
        return

    for lid in sorted(grand.keys()):
        c = grand[lid]
        pct = 100.0 * c / n
        bar = "█" * min(40, int(pct / 2.5 + 0.5))
        warn = "  [样本偏少]" if c < args.min_per_class else ""
        print(f"  id={lid:2d}  count={c:5d}  ({pct:5.1f}%)  {bar}{warn}")

    rare = [lid for lid, c in grand.items() if c < args.min_per_class]
    if rare:
        print(
            f"\n建议: id {sorted(rare)} 低于 --min-per-class={args.min_per_class}；"
            "深度学习上每类通常至少需要数十到数百条「边界清晰」样本，模糊样本会拉低上限。"
            "可补充：公开违规检测数据集、人工剪辑的短片段、或难例数据增强。"
        )


if __name__ == "__main__":
    main()
