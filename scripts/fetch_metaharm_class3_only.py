from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.fetch_metaharm_videos import (
    _build_items,
    _cookie_file_usable,
    _download_one,
    _scan_existing,
    _target_dir,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="仅拉取 MetaHarm->AM3 类3(harmful)")
    ap.add_argument("--target", type=int, default=500)
    ap.add_argument("--max-attempts", type=int, default=1200)
    ap.add_argument("--cookies", type=Path, default=Path("cookies.txt"))
    ap.add_argument(
        "--download-attempts",
        type=int,
        default=5,
        help="每条视频最大下载轮次；>=5 时可启用 web+Cookie 兜底轮次",
    )
    args = ap.parse_args()

    meta_root = Path("video/MetaHarm").resolve()
    video_root = Path("video").resolve()
    report = Path("video/MetaHarm/download_report_class3_only.json").resolve()
    old_reports = [
        Path("video/MetaHarm/download_report.json").resolve(),
        report,
    ]
    target = int(args.target)
    timeout_sec = 50
    max_filesize_mb = 100
    attempts = max(1, int(args.download_attempts))
    max_attempts = int(args.max_attempts)
    cookies = _cookie_file_usable(args.cookies)

    max_bytes = max(1, int(max_filesize_mb)) * 1024 * 1024
    existing_counts, seen_ids = _scan_existing(video_root, max_bytes)
    have = int(existing_counts.get(3, 0))
    print(
        json.dumps(
            {"class": 3, "existing_before": have, "target": target, "max_attempts": max_attempts, "cookies": str(cookies) if cookies else None},
            ensure_ascii=False,
        ),
        flush=True,
    )
    if have >= target:
        print("[done] class 3 already meets target", flush=True)
        return

    known_bad: set[str] = set()
    for rp in old_reports:
        if not rp.is_file():
            continue
        try:
            obj = json.loads(rp.read_text(encoding="utf-8", errors="ignore"))
            for r in obj.get("rows") or []:
                if not isinstance(r, dict):
                    continue
                if int(r.get("label_id", -1)) != 3:
                    continue
                if bool(r.get("ok")):
                    continue
                vid = str(r.get("video_id") or "").strip()
                if vid:
                    known_bad.add(vid)
        except Exception:
            continue

    items = [
        it
        for it in _build_items(meta_root)
        if it.label_id == 3 and it.video_id not in seen_ids and it.video_id not in known_bad
    ]
    print(json.dumps({"known_bad_skip": len(known_bad), "candidate_after_skip": len(items)}, ensure_ascii=False), flush=True)
    out_dir = _target_dir(video_root, 3)
    ok = 0
    fail = 0
    rows: list[dict] = []
    idx = 0
    for it in items:
        if have >= target:
            break
        if idx >= max_attempts:
            print(f"[stop] reached max attempts: {max_attempts}", flush=True)
            break
        idx += 1
        print(f"[{idx}] class3 {have}/{target} | {it.video_id}", flush=True)
        try:
            success = _download_one(it, out_dir, timeout_sec, max_filesize_mb, attempts, cookies)
        except Exception:
            success = False
        print(f"  => {'ok' if success else 'fail'}", flush=True)
        if success:
            ok += 1
            have += 1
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
                "existing_before": int(existing_counts.get(3, 0)),
                "target": target,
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

