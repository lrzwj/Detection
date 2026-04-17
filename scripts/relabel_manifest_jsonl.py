#!/usr/bin/env python3
"""
按当前 label_mapping.yaml 重算 manifest 每行的 label_id / label_name，不重新抽特征。

训练集 Dataset 使用 jsonl 的 label_id，与 .pt 内 label_id 可不同步；本脚本只改清单，不重跑预处理。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from preprocessing.labels import load_label_config, path_to_unified_id


def main() -> None:
    ap = argparse.ArgumentParser(description="manifest jsonl 按路径规则重标 AM3 五类")
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--video-root", type=Path, default=ROOT / "video")
    ap.add_argument("--label-config", type=Path, default=ROOT / "preprocessing/config/label_mapping.yaml")
    ap.add_argument("--dry-run", action="store_true", help="只打印统计，不写回文件")
    args = ap.parse_args()

    video_root = args.video_root.resolve()
    cfg = load_label_config(args.label_config.resolve())
    manifest = args.manifest.resolve()
    text = manifest.read_text(encoding="utf-8", errors="ignore")
    out_lines: list[str] = []
    n_ok = n_err = n_skip = n_changed = 0
    from collections import Counter

    before = Counter()
    after = Counter()

    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            o = json.loads(s)
        except json.JSONDecodeError:
            out_lines.append(line)
            n_err += 1
            continue
        if o.get("error") or "rel_path" not in o:
            out_lines.append(json.dumps(o, ensure_ascii=False))
            n_skip += 1
            continue
        rel = str(o["rel_path"]).replace("\\", "/").lstrip("./")
        vp = (video_root / rel).resolve()
        try:
            vp.relative_to(video_root.resolve())
        except ValueError:
            out_lines.append(json.dumps(o, ensure_ascii=False))
            n_skip += 1
            continue

        old_id = o.get("label_id")
        try:
            if old_id is not None:
                before[int(old_id)] += 1
        except (TypeError, ValueError):
            pass

        new_id, new_name = path_to_unified_id(vp, video_root, cfg)
        if new_id < 0 or new_id > 4:
            new_id = int(cfg.get("default_unified_id", 0))
            id_to_name = {
                c["id"]: c["name"]
                for c in cfg.get("unified_classes", [])
                if isinstance(c, dict) and "id" in c and "name" in c
            }
            new_name = id_to_name.get(new_id, "safe")

        try:
            oid = int(o.get("label_id", -999))
        except (TypeError, ValueError):
            oid = -999
        if oid != new_id:
            n_changed += 1
        after[new_id] += 1

        o["label_id"] = int(new_id)
        o["label_name"] = str(new_name)
        out_lines.append(json.dumps(o, ensure_ascii=False))
        n_ok += 1

    print(
        json.dumps(
            {
                "manifest": str(manifest),
                "lines_relabeled": n_ok,
                "lines_changed_id": n_changed,
                "error_or_other_lines": n_err + n_skip,
                "label_id_counts_before": dict(sorted(before.items())),
                "label_id_counts_after": dict(sorted(after.items())),
            },
            ensure_ascii=False,
            indent=2,
        )
    )

    if args.dry_run:
        print("[dry-run] 未写回文件")
        return

    manifest.write_text("\n".join(out_lines) + ("\n" if out_lines else ""), encoding="utf-8")
    print(f"已写回: {manifest}")


if __name__ == "__main__":
    main()
