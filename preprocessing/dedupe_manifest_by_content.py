"""
按视频文件内容（SHA256）对 manifest 去重：同内容多条只保留一条。

流程：先按文件大小分组；大小唯一的文件直接保留；大小相同的再算 SHA256 分组。
保留规则：同一内容簇内按 rel_path 字典序取第一条（可复现），manifest 行沿用该条的 feature_pt 等字段。

输出：
  --out-manifest   去重后的 manifest（jsonl）
  --report         统计与重复簇明细（json）
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from tqdm import tqdm


def _file_sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _load_manifest_rows(manifest: Path) -> list[dict]:
    rows: list[dict] = []
    with manifest.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                o = json.loads(s)
            except json.JSONDecodeError:
                continue
            if "error" in o or "rel_path" not in o or "feature_pt" not in o:
                continue
            rows.append(o)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="按文件内容 SHA256 对 manifest 去重")
    ap.add_argument("--manifest", type=Path, default=Path("data/processed_asr_ocr_full/manifest.jsonl"))
    ap.add_argument("--video-root", type=Path, default=Path("video"))
    ap.add_argument("--out-manifest", type=Path, default=Path("data/processed_asr_ocr_full/manifest_deduped.jsonl"))
    ap.add_argument("--report", type=Path, default=Path("data/processed_asr_ocr_full/dedupe_content_report.json"))
    ap.add_argument("--dry-run", action="store_true", help="只统计与写 report，不写 out-manifest")
    args = ap.parse_args()

    video_root = args.video_root.resolve()
    rows = _load_manifest_rows(args.manifest)
    by_size: dict[int, list[dict]] = defaultdict(list)
    missing: list[str] = []
    for o in rows:
        rel = o["rel_path"]
        p = (video_root / rel).resolve()
        if not p.exists():
            missing.append(rel)
            continue
        by_size[p.stat().st_size].append(o)

    # 大小唯一 -> 自成一组；大小重复 -> 算 sha256
    content_to_rows: dict[str, list[dict]] = defaultdict(list)
    singleton_sizes = 0
    hashed_files = 0

    for size, group in tqdm(by_size.items(), desc="按大小分组并哈希"):
        if len(group) == 1:
            p = video_root / group[0]["rel_path"]
            # 仍算 hash 才能与「同内容不同大小」极端情况一致；此处大小唯一时同内容必不同大小，用伪键省 hash
            key = f"unique_size:{size}:{group[0]['rel_path']}"
            content_to_rows[key].extend(group)
            singleton_sizes += 1
            continue
        for o in group:
            p = video_root / o["rel_path"]
            digest = _file_sha256(p)
            content_to_rows[digest].append(o)
            hashed_files += 1

    # 每个内容簇选 keeper（rel_path 最小）
    keepers: list[dict] = []
    duplicates_removed = 0
    clusters_multi = 0
    cluster_examples: list[dict] = []

    # 稳定排序：先按 keeper rel_path
    keys_sorted = sorted(content_to_rows.keys())
    for key in keys_sorted:
        group = content_to_rows[key]
        group.sort(key=lambda x: x["rel_path"])
        keepers.append(group[0])
        if len(group) > 1:
            clusters_multi += 1
            duplicates_removed += len(group) - 1
            if len(cluster_examples) < 30:
                cluster_examples.append(
                    {
                        "content_key_prefix": key[:16] + "..." if len(key) > 20 else key,
                        "n": len(group),
                        "keeper": group[0]["rel_path"],
                        "dropped": [g["rel_path"] for g in group[1:]],
                    }
                )

    keepers.sort(key=lambda x: x["rel_path"])

    report = {
        "source_manifest": str(args.manifest).replace("\\", "/"),
        "video_root": str(video_root).replace("\\", "/"),
        "input_rows": len(rows),
        "missing_video_files": len(missing),
        "size_groups": len(by_size),
        "singleton_size_groups": singleton_sizes,
        "files_sha256_hashed": hashed_files,
        "content_clusters": len(content_to_rows),
        "clusters_with_duplicates": clusters_multi,
        "output_rows": len(keepers),
        "duplicates_removed": duplicates_removed,
        "missing_sample": missing[:20],
        "cluster_examples": cluster_examples,
    }

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    if not args.dry_run:
        args.out_manifest.parent.mkdir(parents=True, exist_ok=True)
        with args.out_manifest.open("w", encoding="utf-8") as f:
            for rec in keepers:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(json.dumps({k: report[k] for k in report if k != "cluster_examples"}, ensure_ascii=False, indent=2))
    print(f"报告: {args.report}")
    if not args.dry_run:
        print(f"去重 manifest: {args.out_manifest} ({len(keepers)} 条)")


if __name__ == "__main__":
    main()
