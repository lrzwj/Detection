"""
从已 clone 的 MultiHateClip（默认 video/07_hate/MultiHateClip）读取英文标注 TSV，
用 yt-dlp 按 Majority_Voting 下载少量 YouTube 样本到对应 video 子目录（供研究/审核训练）。

需要：已安装 yt-dlp；遵守 YouTube ToS 与数据集许可；仇恨内容仅限合规研究环境。

用法（项目根）:
  python scripts/fetch_multihateclip_youtube_sample.py --max-normal 8 --max-hateful 8 --max-offensive 4
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _read_ids(tsv: Path) -> tuple[list[str], list[str], list[str]]:
    normal: list[str] = []
    hateful: list[str] = []
    offensive: list[str] = []
    with tsv.open("r", encoding="utf-8", newline="") as f:
        r = csv.DictReader(f, delimiter="\t")
        for row in r:
            vid = (row.get("Video_ID") or "").strip()
            if not vid:
                continue
            lab = (row.get("Majority_Voting") or "").strip()
            if lab == "Normal" and len(normal) < 5000:
                normal.append(vid)
            elif lab == "Hateful":
                hateful.append(vid)
            elif lab == "Offensive":
                offensive.append(vid)
    return normal, hateful, offensive


def _dl(out_dir: Path, video_id: str, timeout: int) -> bool:
    out_dir.mkdir(parents=True, exist_ok=True)
    url = f"https://www.youtube.com/watch?v={video_id}"
    template = str((out_dir / "%(id)s.%(ext)s").resolve())
    cmd = [
        "yt-dlp",
        "--no-update",
        "--no-playlist",
        "--no-part",
        # 单文件 mp4，避免依赖 ffmpeg 合并音视频（无 ffmpeg 时 merge 会失败）
        "-f",
        "best[ext=mp4]/best",
        "-o",
        template,
        url,
    ]
    try:
        p = subprocess.run(
            cmd,
            cwd=str(ROOT),
            timeout=timeout,
            capture_output=True,
            text=True,
        )
        return p.returncode == 0
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--multihate-root",
        type=Path,
        default=ROOT / "video" / "07_hate" / "MultiHateClip",
    )
    ap.add_argument("--max-normal", type=int, default=6)
    ap.add_argument("--max-hateful", type=int, default=6)
    ap.add_argument("--max-offensive", type=int, default=3)
    ap.add_argument("--timeout", type=int, default=120)
    args = ap.parse_args()

    tsv = args.multihate_root / "English_data" / "annotation" / "train.tsv"
    if not tsv.is_file():
        print(f"未找到 {tsv}，请先: git clone 到 video/07_hate/MultiHateClip")
        sys.exit(1)

    normal, hateful, offensive = _read_ids(tsv)
    # 输出路径需含 path_rules 段名：00_safe / 07_hate
    out_n = ROOT / "video" / "00_safe" / "_multihate_youtube" / "Normal"
    out_h = ROOT / "video" / "07_hate" / "_multihate_youtube" / "Hateful"
    out_o = ROOT / "video" / "07_hate" / "_multihate_youtube" / "Offensive"

    jobs: list[tuple[str, Path, str]] = []
    for vid in normal[: max(0, args.max_normal)]:
        jobs.append((vid, out_n, "normal"))
    for vid in hateful[: max(0, args.max_hateful)]:
        jobs.append((vid, out_h, "hateful"))
    for vid in offensive[: max(0, args.max_offensive)]:
        jobs.append((vid, out_o, "offensive"))

    ok = 0
    for vid, odir, tag in jobs:
        print(f"[{tag}] {vid} …")
        if _dl(odir, vid, args.timeout):
            ok += 1
            print("  ok")
        else:
            print("  fail (下架/地区限制/超时)")
    print(f"完成: 成功 {ok}/{len(jobs)}")


if __name__ == "__main__":
    main()
