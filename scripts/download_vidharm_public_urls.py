from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path


def _provider(url: str) -> str:
    u = (url or "").lower()
    if "youtube.com/watch" in u or "youtu.be/" in u:
        return "youtube"
    if "media.clipsource.com/clip/" in u:
        return "clipsource"
    return "other"


def main() -> None:
    ap = argparse.ArgumentParser(description="Download publicly accessible VidHarm URLs with yt-dlp")
    ap.add_argument("--trailer-info", type=Path, default=Path("data/external_raw/vidharm_repo/trailer_info.json"))
    ap.add_argument("--out-dir", type=Path, default=Path("video/Harmful Content/VidHarmAuto"))
    ap.add_argument("--max-youtube", type=int, default=80)
    ap.add_argument("--max-clipsource", type=int, default=120)
    ap.add_argument("--timeout-seconds", type=int, default=25)
    ap.add_argument("--per-url-hard-timeout", type=int, default=40)
    args = ap.parse_args()

    info = json.loads(args.trailer_info.read_text(encoding="utf-8"))
    urls: list[str] = []
    for v in info.values():
        if not isinstance(v, dict):
            continue
        u = v.get("url", "")
        if isinstance(u, str) and u.strip():
            urls.append(u.strip())

    yt_urls = [u for u in urls if _provider(u) == "youtube"][: max(0, args.max_youtube)]
    cs_urls = [u for u in urls if _provider(u) == "clipsource"][: max(0, args.max_clipsource)]
    queue = yt_urls + cs_urls

    args.out_dir.mkdir(parents=True, exist_ok=True)
    report_rows: list[dict] = []
    ok = 0
    for idx, u in enumerate(queue, 1):
        prov = _provider(u)
        template = str(args.out_dir / f"{prov}_%(id)s.%(ext)s")
        cmd = [
            "yt-dlp",
            "--no-update",
            "--no-playlist",
            "--socket-timeout",
            str(args.timeout_seconds),
            "-f",
            "mp4/best",
            "-o",
            template,
            u,
        ]
        try:
            r = subprocess.run(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=max(5, int(args.per_url_hard_timeout)),
            )
            success = r.returncode == 0
        except subprocess.TimeoutExpired:
            success = False
        if success:
            ok += 1
        report_rows.append({"idx": idx, "provider": prov, "url": u, "ok": success})

    report_path = args.out_dir / "download_attempts.json"
    report_path.write_text(json.dumps(report_rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        {
            "tried": len(queue),
            "ok": ok,
            "failed": len(queue) - ok,
            "youtube_tried": len(yt_urls),
            "clipsource_tried": len(cs_urls),
            "out_dir": str(args.out_dir),
            "report": str(report_path),
        }
    )


if __name__ == "__main__":
    main()
