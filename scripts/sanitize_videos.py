#!/usr/bin/env python3
"""
快速筛查并隔离损坏视频，避免预处理阶段长时间卡在坏文件上反复报错。
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import cv2


VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


def _is_bad_video(path: Path, min_size_kb: int) -> tuple[bool, str]:
    try:
        sz = path.stat().st_size
    except OSError:
        return True, "stat_failed"
    if sz < max(1, int(min_size_kb)) * 1024:
        return True, "too_small"
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        return True, "open_failed"
    ok, _ = cap.read()
    cap.release()
    if not ok:
        return True, "read_first_frame_failed"
    return False, "ok"


def main() -> int:
    ap = argparse.ArgumentParser(description="扫描目录中的视频并隔离损坏文件")
    ap.add_argument("--video-root", type=Path, default=Path("video"))
    ap.add_argument(
        "--scan-prefix",
        type=str,
        default="03_harmful/YouTubeSearch,04_suicide_self_harm/YouTubeSearch",
        help="逗号分隔：仅扫描这些相对 video-root 的子目录",
    )
    ap.add_argument("--bad-dir", type=Path, default=Path("video/_bad_videos"))
    ap.add_argument("--min-size-kb", type=int, default=100)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    root = args.video_root.resolve()
    bad_root = args.bad_dir.resolve()
    prefixes = [p.strip().replace("\\", "/").strip("/") for p in args.scan_prefix.split(",") if p.strip()]

    scanned = 0
    moved = 0
    bad_rows: list[dict] = []
    for rel in prefixes:
        d = root / rel
        if not d.is_dir():
            continue
        for fp in d.rglob("*"):
            if not fp.is_file() or fp.suffix.lower() not in VIDEO_EXTS:
                continue
            scanned += 1
            bad, reason = _is_bad_video(fp, args.min_size_kb)
            if not bad:
                continue
            rel_path = fp.relative_to(root)
            row = {"path": str(rel_path).replace("\\", "/"), "reason": reason}
            bad_rows.append(row)
            if args.dry_run:
                continue
            dst = bad_root / rel_path
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(fp), str(dst))
            moved += 1

    report = {
        "video_root": str(root).replace("\\", "/"),
        "scan_prefix": prefixes,
        "scanned": scanned,
        "bad_found": len(bad_rows),
        "moved": moved,
        "dry_run": bool(args.dry_run),
        "bad_dir": str(bad_root).replace("\\", "/"),
        "rows": bad_rows[:2000],
    }
    out = root / "_bad_videos" / "sanitize_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"ok": True, "scanned": scanned, "bad_found": len(bad_rows), "moved": moved, "report": str(out)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
