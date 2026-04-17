"""
按关键词从 YouTube 增量补充 AM3 类3（有害内容）视频，落盘到 label_mapping 的 03_harmful 下。

说明：MetaHarm 清单里大量链接已失效/私有/需年龄验证，成功率极低；本脚本用公开检索候选，
关键词偏「科普/反诈/反仇恨/反虚假信息」等，避免与 4 类自杀检索重叠。
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.fetch_metaharm_videos import _cookie_file_usable, _scan_existing


@dataclass
class Item:
    video_id: str
    url: str
    label_id: int = 3


def _scan_class3_existing(video_root: Path, max_bytes: int) -> set[str]:
    """与 label_mapping 中映射到类3的目录一致。"""
    stems: set[str] = set()
    dirs = [
        video_root / "03_harmful",
        video_root / "05_disinformation",
        video_root / "07_hate",
        video_root / "09_other_violation",
        video_root / "10_illegal_act",
        video_root / "Harmful Content",
    ]
    for d in dirs:
        if not d.is_dir():
            continue
        for pat in ("*.mp4", "*.webm", "*.mkv", "*.avi", "*.mov"):
            for fp in d.rglob(pat):
                try:
                    sz = fp.stat().st_size
                except OSError:
                    continue
                if 1024 < sz <= max_bytes:
                    stems.add(fp.stem)
    return stems


def _search_youtube_ids(query: str, limit: int) -> list[str]:
    cmd = [
        "yt-dlp",
        "--flat-playlist",
        "--skip-download",
        "--print",
        "%(id)s",
        f"ytsearch{max(1, int(limit))}:{query}",
    ]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for line in (p.stdout or "").splitlines():
        vid = line.strip()
        if len(vid) < 6 or vid in seen:
            continue
        seen.add(vid)
        out.append(vid)
    return out


def _download_one_2plus1_cookie(
    item: Item,
    out_dir: Path,
    timeout_sec: int,
    max_filesize_mb: int,
    cookies: Path | None,
) -> bool:
    out_dir.mkdir(parents=True, exist_ok=True)
    cookie_file = _cookie_file_usable(cookies)
    output_tpl = str((out_dir / "%(id)s.%(ext)s").resolve())
    max_mb = max(1, int(max_filesize_mb))
    common = [
        "yt-dlp",
        "--no-update",
        "--no-playlist",
        "--no-part",
        "--retries",
        "2",
        "--max-filesize",
        f"{max_mb}M",
        "--socket-timeout",
        str(min(20, max(8, int(timeout_sec) // 3))),
        "-o",
        output_tpl,
    ]
    stages: list[list[str]] = [
        [
            "-f",
            "18/best[ext=mp4][vcodec!=none][acodec!=none]/best[vcodec!=none][acodec!=none]/worst",
            "--extractor-args",
            "youtube:player_client=android",
            item.url,
        ],
        ["-f", "18/best/best", "--extractor-args", "youtube:player_client=android", item.url],
    ]
    if cookie_file is not None:
        stages.append(
            [
                "--cookies",
                str(cookie_file),
                "-f",
                "best/worst",
                "--extractor-args",
                "youtube:player_client=web",
                item.url,
            ]
        )
    for extra in stages:
        cmd = common + extra
        try:
            p = subprocess.run(cmd, timeout=int(timeout_sec), capture_output=True, text=True)
        except subprocess.TimeoutExpired:
            continue
        if p.returncode == 0:
            return True
    return False


def main() -> None:
    ap = argparse.ArgumentParser(description="按关键词从 YouTube 增量补充 AM3 类3（有害）视频")
    ap.add_argument("--target", type=int, default=500, help="类3总目标数量（含已有各目录）")
    ap.add_argument("--max-attempts", type=int, default=1200)
    ap.add_argument("--timeout-sec", type=int, default=50)
    ap.add_argument("--max-filesize-mb", type=int, default=100)
    ap.add_argument("--cookies", type=Path, default=Path("cookies.txt"))
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("video/03_harmful/YouTubeSearch"),
        help="保存目录（需在 03_harmful 下以便标签=3）",
    )
    ap.add_argument("--query-limit-each", type=int, default=300)
    args = ap.parse_args()

    queries = [
        "cyberbullying prevention psa",
        "online hate speech awareness campaign",
        "disinformation fact check educational",
        "scam awareness public service announcement",
        "phishing awareness video",
        "social media harassment explained",
        "extremism prevention documentary",
        "网络暴力 科普 宣传",
        "电信诈骗 防范 宣传",
        "虚假信息 识别 科普",
    ]

    video_root = Path("video").resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    report = Path("video/03_harmful/download_report_class3_search.json").resolve()
    cookies = _cookie_file_usable(args.cookies)

    max_bytes = max(1, int(args.max_filesize_mb)) * 1024 * 1024
    _, seen_ids = _scan_existing(video_root, max_bytes)
    class3_seen = _scan_class3_existing(video_root, max_bytes)
    seen_ids |= class3_seen
    have = len(class3_seen)

    print(
        json.dumps(
            {
                "class": 3,
                "existing_before": have,
                "target": int(args.target),
                "max_attempts": int(args.max_attempts),
                "out_dir": str(out_dir).replace("\\", "/"),
                "cookies": str(cookies) if cookies else None,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    if have >= int(args.target):
        print("[done] class 3 already meets target", flush=True)
        return

    candidates: list[Item] = []
    cseen: set[str] = set()
    for q in queries:
        ids = _search_youtube_ids(q, int(args.query_limit_each))
        for vid in ids:
            if vid in cseen or vid in seen_ids:
                continue
            cseen.add(vid)
            candidates.append(Item(video_id=vid, url=f"https://www.youtube.com/watch?v={vid}"))
    print(json.dumps({"candidate_after_dedupe": len(candidates)}, ensure_ascii=False), flush=True)

    ok = 0
    fail = 0
    rows: list[dict] = []
    idx = 0
    for it in candidates:
        if have >= int(args.target):
            break
        if idx >= int(args.max_attempts):
            print(f"[stop] reached max attempts: {int(args.max_attempts)}", flush=True)
            break
        idx += 1
        print(f"[{idx}] class3 {have}/{int(args.target)} | {it.video_id}", flush=True)
        try:
            success = _download_one_2plus1_cookie(
                it,
                out_dir,
                int(args.timeout_sec),
                int(args.max_filesize_mb),
                cookies,
            )
        except Exception:
            success = False
        print(f"  => {'ok' if success else 'fail'}", flush=True)
        if success:
            ok += 1
            have += 1
            seen_ids.add(it.video_id)
        else:
            fail += 1
        rows.append(
            {
                "idx": idx,
                "video_id": it.video_id,
                "url": it.url,
                "label_id": 3,
                "ok": bool(success),
                "saved_dir": str(out_dir).replace("\\", "/"),
            }
        )

    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(
        json.dumps(
            {
                "class": 3,
                "existing_before": len(class3_seen),
                "target": int(args.target),
                "have_after": have,
                "ok_new": ok,
                "fail_new": fail,
                "rows": rows,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps({"class": 3, "have_after": have, "ok_new": ok, "fail_new": fail, "report": str(report)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
