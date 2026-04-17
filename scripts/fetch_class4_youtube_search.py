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
    label_id: int = 4


def _scan_class4_existing(video_root: Path, max_bytes: int) -> set[str]:
    stems: set[str] = set()
    dirs = [
        video_root / "Suicide",
        video_root / "04_suicide_self_harm",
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
    out = []
    seen = set()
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
        ["-f", "18/best[ext=mp4][vcodec!=none][acodec!=none]/best[vcodec!=none][acodec!=none]/worst", "--extractor-args", "youtube:player_client=android", item.url],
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
    ap = argparse.ArgumentParser(description="按关键词从 YouTube 增量补充 AM3 类4（自杀自残）视频")
    ap.add_argument("--target", type=int, default=500, help="类4总目标数量（含已有）")
    ap.add_argument("--max-attempts", type=int, default=800, help="本轮最多尝试下载条数")
    ap.add_argument("--timeout-sec", type=int, default=50)
    ap.add_argument("--max-filesize-mb", type=int, default=100)
    ap.add_argument("--cookies", type=Path, default=Path("cookies.txt"))
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("video/04_suicide_self_harm/YouTubeSearch"),
        help="保存目录",
    )
    ap.add_argument(
        "--query-limit-each",
        type=int,
        default=250,
        help="每个关键词抓取的候选视频数量上限（仅用于拿 id）",
    )
    args = ap.parse_args()

    queries = [
        "suicide prevention campaign short film",
        "self harm warning video",
        "suicide attempt news clip",
        "self harm documentary",
        "自杀 现场 监控",
        "自残 视频 警示",
        "轻生 新闻 视频",
        "suicidal behavior cctv",
    ]

    video_root = Path("video").resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    report = Path("video/04_suicide_self_harm/download_report_class4_search.json").resolve()
    cookies = _cookie_file_usable(args.cookies)

    max_bytes = max(1, int(args.max_filesize_mb)) * 1024 * 1024
    _, seen_ids = _scan_existing(video_root, max_bytes)
    class4_seen = _scan_class4_existing(video_root, max_bytes)
    seen_ids |= class4_seen
    have = len(class4_seen)

    print(
        json.dumps(
            {
                "class": 4,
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
        print("[done] class 4 already meets target", flush=True)
        return

    candidates: list[Item] = []
    cseen = set()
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
        print(f"[{idx}] class4 {have}/{int(args.target)} | {it.video_id}", flush=True)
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
                "label_id": 4,
                "ok": bool(success),
                "saved_dir": str(out_dir).replace("\\", "/"),
            }
        )

    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(
        json.dumps(
            {
                "class": 4,
                "existing_before": len(class4_seen),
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
    print(json.dumps({"class": 4, "have_after": have, "ok_new": ok, "fail_new": fail, "report": str(report)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
