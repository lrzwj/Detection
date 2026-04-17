from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description="Download public ClipSource URLs from VidHarm trailer_info.json")
    ap.add_argument("--trailer-info", type=Path, default=Path("data/external_raw/vidharm_repo/trailer_info.json"))
    ap.add_argument("--out-dir", type=Path, default=Path("video/Harmful Content/VidHarmClipSource"))
    ap.add_argument("--max-items", type=int, default=30)
    args = ap.parse_args()

    info = json.loads(args.trailer_info.read_text(encoding="utf-8"))
    urls: list[str] = []
    for v in info.values():
        if not isinstance(v, dict):
            continue
        u = v.get("url", "")
        if isinstance(u, str) and "media.clipsource.com/clip/" in u:
            urls.append(u)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ok = 0
    tried = 0
    for u in urls[: max(0, args.max_items)]:
        tried += 1
        cmd = [
            "yt-dlp",
            "--no-update",
            "--no-playlist",
            "-f",
            "mp4/best",
            "-o",
            str(args.out_dir / "clipsource_%(id)s.%(ext)s"),
            u,
        ]
        r = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if r.returncode == 0:
            ok += 1

    print({"total_urls": len(urls), "tried": tried, "success": ok, "out_dir": str(args.out_dir)})


if __name__ == "__main__":
    main()
