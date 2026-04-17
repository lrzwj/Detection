from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass
class Item:
    video_id: str
    url: str
    label_id: int
    label_name: str
    source: str
    harm_code: str


def _prepend_nodejs_to_path_windows() -> None:
    """未重启终端时 PATH 可能无 node；yt-dlp 用 Node 跑 EJS 解签。"""
    if os.name != "nt":
        return
    for base in (Path(r"C:\Program Files\nodejs"), Path(r"C:\Program Files (x86)\nodejs")):
        if (base / "node.exe").is_file():
            extra = str(base)
            path = os.environ.get("PATH", "")
            if extra.lower() not in path.lower():
                os.environ["PATH"] = extra + os.pathsep + path
            return


CODE_TO_LABEL = {
    "PH": (1, "violence"),
    "SXL": (2, "adult_sensitive"),
    "IH": (3, "harmful"),
    "HH": (3, "harmful"),
    "ADD": (3, "harmful"),
    "CB": (3, "harmful"),
}


def _cookie_file_usable(path: Path | None) -> Path | None:
    """存在且可读则返回 resolve 后的路径，否则 None（不抛错、不中断脚本）。"""
    if path is None:
        return None
    try:
        p = path.expanduser().resolve()
        if not p.is_file():
            return None
        with p.open("rb") as f:
            f.read(1)
        return p
    except OSError:
        return None


def _norm_code(x: object) -> str:
    s = str(x or "").upper().strip()
    s = s.replace("NO AGREEMENT", "")
    parts = [p.strip() for p in s.replace("  ", " ").split(",") if p.strip()]
    for p in parts:
        if p in CODE_TO_LABEL:
            return p
    return ""


def _build_items(meta_root: Path) -> list[Item]:
    harmful_xlsx = meta_root / "Harmful _full_agreement.xlsx"
    harmless_xlsx = meta_root / "Domain Experts" / "Harmless.xlsx"
    if not harmful_xlsx.is_file() or not harmless_xlsx.is_file():
        raise FileNotFoundError("MetaHarm 标注文件不完整：需要 Harmful _full_agreement.xlsx 和 Domain Experts/Harmless.xlsx")

    harmful_df = pd.read_excel(harmful_xlsx)
    harmless_df = pd.read_excel(harmless_xlsx)

    by_id: dict[str, Item] = {}

    for _, r in harmful_df.iterrows():
        vid = str(r.get("video_id") or "").strip()
        if not vid:
            continue
        url = str(r.get("links") or r.get("link") or "").strip()
        if not url:
            url = f"https://www.youtube.com/watch?v={vid}"
        code = _norm_code(r.get("maj_harmcat"))
        if not code:
            code = _norm_code(r.get("all_harmcat"))
        if not code:
            continue
        lid, lname = CODE_TO_LABEL[code]
        by_id[vid] = Item(vid, url, lid, lname, "full_agreement_harmful", code)

    for _, r in harmless_df.iterrows():
        vid = str(r.get("video_id") or "").strip()
        if not vid or vid in by_id:
            continue
        url = str(r.get("links") or r.get("link") or "").strip()
        if not url:
            url = f"https://www.youtube.com/watch?v={vid}"
        by_id[vid] = Item(vid, url, 0, "safe", "domain_experts_harmless", "SAFE")

    # 优先拉取有害类，再拉安全类，尽快形成可训练的正样本池。
    return sorted(by_id.values(), key=lambda z: (-z.label_id, z.video_id))


def _target_dir(video_root: Path, label_id: int) -> Path:
    if label_id == 0:
        return video_root / "00_safe" / "MetaHarm"
    if label_id == 1:
        return video_root / "01_violence" / "MetaHarm"
    if label_id == 2:
        return video_root / "02_adult_sensitive" / "MetaHarm"
    return video_root / "03_harmful" / "MetaHarm"


# yt-dlp 可能落盘为 mp4 / webm / mkv（无 ffmpeg 时避免选需合并的流）
_OUTPUT_EXTS = ("mp4", "webm", "mkv")


def _media_paths(out_dir: Path, video_id: str) -> list[Path]:
    return [out_dir / f"{video_id}.{ext}" for ext in _OUTPUT_EXTS]


def _find_valid_media(out_dir: Path, video_id: str, max_bytes: int) -> Path | None:
    for p in _media_paths(out_dir, video_id):
        try:
            sz = p.stat().st_size
        except OSError:
            continue
        if 1024 < sz <= max_bytes:
            return p
    return None


def _clean_temp_parts(out_dir: Path, video_id: str, su) -> None:
    for ext in _OUTPUT_EXTS:
        su(out_dir / f"{video_id}.{ext}.part")
        su(out_dir / f"{video_id}.{ext}.ytdl")


def _unlink_downloaded_media(out_dir: Path, video_id: str, su) -> None:
    for p in _media_paths(out_dir, video_id):
        su(p)
    _clean_temp_parts(out_dir, video_id, su)


def _scan_existing(video_root: Path, max_bytes: int) -> tuple[dict[int, int], set[str]]:
    counts = {0: 0, 1: 0, 2: 0, 3: 0}
    seen_ids: set[str] = set()
    for lid in (0, 1, 2, 3):
        d = _target_dir(video_root, lid)
        if not d.is_dir():
            continue
        got_stem: set[str] = set()
        for pat in ("*.mp4", "*.webm", "*.mkv"):
            for fp in d.glob(pat):
                if fp.stem in got_stem:
                    continue
                try:
                    sz = fp.stat().st_size
                except OSError:
                    continue
                if 1024 < sz <= max_bytes:
                    got_stem.add(fp.stem)
                    counts[lid] += 1
                    seen_ids.add(fp.stem)
    return counts, seen_ids


def _download_one(
    item: Item,
    out_dir: Path,
    timeout_sec: int,
    max_filesize_mb: int,
    download_attempts: int,
    cookies: Path | None,
) -> bool:
    def _safe_unlink(p: Path) -> None:
        try:
            p.unlink(missing_ok=True)
        except PermissionError:
            pass

    max_bytes = max(1, int(max_filesize_mb)) * 1024 * 1024
    out_dir.mkdir(parents=True, exist_ok=True)
    if _find_valid_media(out_dir, item.video_id, max_bytes) is not None:
        return True
    for p in _media_paths(out_dir, item.video_id):
        if not p.is_file():
            continue
        try:
            sz = p.stat().st_size
        except OSError:
            continue
        if sz <= 1024 or sz > max_bytes:
            _safe_unlink(p)
    _clean_temp_parts(out_dir, item.video_id, _safe_unlink)

    # 默认全程不传 --cookies，以便使用 android 客户端（与 Cookie 互斥时不会被 yt-dlp 禁用）。
    # 无 Cookie 时「web」客户端常因缺 EJS 大量失败，故不再作为常规前置轮次。
    fmt_progressive = (
        "18/best[ext=mp4][vcodec!=none][acodec!=none]/"
        "best[ext=webm][vcodec!=none][acodec!=none]/"
        "best[vcodec!=none][acodec!=none]/worst"
    )
    ex_android = "youtube:player_client=android"
    cookie_path = _cookie_file_usable(cookies)
    has_cookie_file = cookie_path is not None
    stages: list[tuple[str, list[str], bool]] = [
        (
            "android 主格式链",
            ["-f", fmt_progressive, "--extractor-args", ex_android, item.url],
            False,
        ),
        (
            "android 宽松(18/best)",
            ["-f", "18/best/best", "--extractor-args", ex_android, item.url],
            False,
        ),
        ("默认 best/worst", ["-f", "best/worst", item.url], False),
    ]
    if has_cookie_file:
        stages.extend(
            [
                (
                    "web + Cookie（可选，年龄验证等）",
                    ["-f", fmt_progressive, "--extractor-args", "youtube:player_client=web", item.url],
                    True,
                ),
                ("best/worst + Cookie", ["-f", "best/worst", item.url], True),
            ]
        )

    cap = max(1, int(download_attempts))
    use_stages = stages[: min(cap, len(stages))]
    n_ck = sum(1 for _, _, uc in use_stages if uc)
    if n_ck:
        print(
            f"  ... yt-dlp 最多 {len(use_stages)} 轮（其中 {n_ck} 轮含 Cookie），每轮≤{timeout_sec}s",
            flush=True,
        )
    else:
        print(
            f"  ... yt-dlp 最多 {len(use_stages)} 轮，无 Cookie（android 优先），每轮≤{timeout_sec}s",
            flush=True,
        )

    base_core = [
        "yt-dlp",
        "--no-update",
        "--no-playlist",
        "--no-part",
        "--retries",
        "2",
        "--max-filesize",
        f"{int(max_filesize_mb)}M",
        "--socket-timeout",
        str(min(20, max(8, int(timeout_sec) // 3))),
        "-o",
        str((out_dir / "%(id)s.%(ext)s").resolve()),
    ]

    for ai, (label, extra, use_cookies) in enumerate(use_stages, 1):
        cmd = list(base_core)
        if use_cookies:
            ck = _cookie_file_usable(cookies)
            if ck is None:
                print(f"  ... 第{ai}轮跳过 [{label}]（Cookie 文件不可用）", flush=True)
                continue
            cmd.extend(["--cookies", str(ck)])
        cmd.extend(extra)
        t0 = time.monotonic()
        timed_out = False
        try:
            p = subprocess.run(cmd, timeout=timeout_sec, capture_output=True, text=True)
        except subprocess.TimeoutExpired:
            p = None
            timed_out = True
        dt = time.monotonic() - t0
        got = _find_valid_media(out_dir, item.video_id, max_bytes)
        ok = p is not None and p.returncode == 0 and got is not None
        if ok:
            print(f"  ... 第{ai}轮成功 [{label}] 用时 {dt:.1f}s", flush=True)
            return True
        if timed_out or (p is None):
            print(
                f"  ... 第{ai}轮失败 [{label}]：已到 {timeout_sec}s 上限",
                flush=True,
            )
        else:
            err = ""
            if p.stderr or p.stdout:
                lines = (p.stderr or p.stdout or "").strip().splitlines()
                err = lines[-1] if lines else ""
            print(
                f"  ... 第{ai}轮失败 [{label}] 用时 {dt:.1f}s"
                + (f" | {err[:160]}" if err else ""),
                flush=True,
            )
        _unlink_downloaded_media(out_dir, item.video_id, _safe_unlink)
    return False


def main() -> None:
    ap = argparse.ArgumentParser(description="按 MetaHarm 标注下载视频并映射到 0~4 训练目录")
    ap.add_argument("--meta-root", type=Path, default=Path("video/MetaHarm"))
    ap.add_argument("--video-root", type=Path, default=Path("video"))
    ap.add_argument("--report", type=Path, default=Path("video/MetaHarm/download_report.json"))
    ap.add_argument(
        "--max-downloads",
        type=int,
        default=0,
        help="0 不限制；>0 为全局「尝试条数」上限（跨四类累计，达上限即停）",
    )
    ap.add_argument(
        "--target-per-class",
        type=int,
        default=200,
        help="每个训练类（0/1/2/3）目标样本数；该目录下已达标则本类不再拉取",
    )
    ap.add_argument("--max-filesize-mb", type=int, default=100, help="单视频大小上限（MB）")
    ap.add_argument(
        "--timeout-sec",
        type=int,
        default=50,
        help="单轮 yt-dlp 最长等待（秒）；过短会大量“假失败”（进程被掐断）",
    )
    ap.add_argument(
        "--download-attempts",
        type=int,
        default=3,
        help="每条视频最多尝试轮数。默认 3：android 主链→android 宽松→best/worst（均无 Cookie）。"
        "若使用 --cookies 且需走到 web+Cookie，请设为 5+",
    )
    ap.add_argument(
        "--cookies",
        type=Path,
        default=None,
        help="（可选）Netscape cookies.txt；仅显式指定时启用，不再自动读当前目录 cookies.txt",
    )
    ap.add_argument(
        "--no-cookies",
        action="store_true",
        help="强制不使用 Cookie（即使传了 --cookies 也忽略）",
    )
    args = ap.parse_args()
    _prepend_nodejs_to_path_windows()

    cookie_file: Path | None = None
    if args.no_cookies:
        print("[cookies] 已禁用（--no-cookies），全程无 Cookie", flush=True)
    elif args.cookies is not None:
        u = _cookie_file_usable(args.cookies)
        if u is None:
            print(
                f"[cookies] 路径不可用，按无 Cookie 下载: {args.cookies}",
                flush=True,
            )
        else:
            cookie_file = u
            print(f"[cookies] 启用: {cookie_file}", flush=True)
            print(
                "[hint] 已启用 Cookie 时，后两轮为 web+Cookie；若失败请 yt-dlp -U 或安装 Node（EJS）。",
                flush=True,
            )

    video_root = args.video_root.resolve()
    items = _build_items(args.meta_root.resolve())
    existing_counts, seen_ids = _scan_existing(video_root, max(1, args.max_filesize_mb) * 1024 * 1024)

    pools: dict[int, list[Item]] = defaultdict(list)
    for it in items:
        if it.video_id in seen_ids:
            continue
        pools[it.label_id].append(it)

    target = int(args.target_per_class)
    needed = {lid: max(0, target - existing_counts.get(lid, 0)) for lid in (0, 1, 2, 3)}
    max_attempts_cap = args.max_downloads if args.max_downloads and args.max_downloads > 0 else None
    pool_sizes = {lid: len(pools.get(lid, [])) for lid in (0, 1, 2, 3)}

    print(
        "[hint] YouTube / yt-dlp 策略常变；若昨天正常今天报错，可先执行: yt-dlp -U",
        flush=True,
    )
    print(
        json.dumps(
            {
                "target_per_class": target,
                "existing_before": existing_counts,
                "needed_before": needed,
                "pool_sizes_remaining": pool_sizes,
                "mode": "fill_until_target_per_class",
                "max_attempts_cap": max_attempts_cap,
                "cookies": str(cookie_file) if cookie_file else None,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    if all(existing_counts.get(lid, 0) >= target for lid in (0, 1, 2, 3)):
        print("[done] 各类已满足目标数量，无需下载。", flush=True)

    have: dict[int, int] = {lid: existing_counts.get(lid, 0) for lid in (0, 1, 2, 3)}
    ok = 0
    fail = 0
    ok_by_label = {0: 0, 1: 0, 2: 0, 3: 0}
    fail_by_label = {0: 0, 1: 0, 2: 0, 3: 0}
    rows: list[dict] = []
    attempt_idx = 0
    stopped_by_cap = False

    for lid in (1, 2, 3, 0):
        if stopped_by_cap:
            break
        if have[lid] >= target:
            print(f"[skip-class] id={lid} 已有 {have[lid]}/{target}，跳过", flush=True)
            continue
        pool = pools.get(lid, [])
        pi = 0
        while have[lid] < target and pi < len(pool):
            if max_attempts_cap is not None and attempt_idx >= max_attempts_cap:
                print(
                    f"[stop] 已达全局尝试上限 --max-downloads={max_attempts_cap}",
                    flush=True,
                )
                stopped_by_cap = True
                break
            it = pool[pi]
            pi += 1
            attempt_idx += 1
            d = _target_dir(video_root, lid)
            print(
                f"[{attempt_idx}] 类{lid} {have[lid]}/{target} | {it.video_id} -> {it.label_name}",
                flush=True,
            )
            try:
                success = _download_one(
                    it,
                    d,
                    args.timeout_sec,
                    args.max_filesize_mb,
                    args.download_attempts,
                    cookie_file,
                )
            except Exception:
                success = False
            print(f"  => {'ok' if success else 'fail'}", flush=True)
            ok += int(success)
            fail += int(not success)
            if success:
                ok_by_label[lid] += 1
                have[lid] += 1
                seen_ids.add(it.video_id)
            else:
                fail_by_label[lid] += 1
            rows.append(
                {
                    "idx": attempt_idx,
                    "video_id": it.video_id,
                    "url": it.url,
                    "label_id": it.label_id,
                    "label_name": it.label_name,
                    "harm_code": it.harm_code,
                    "source": it.source,
                    "ok": success,
                    "saved_dir": str(d).replace("\\", "/"),
                }
            )
            if attempt_idx % 50 == 0:
                print(
                    f"[progress] attempts={attempt_idx} ok={ok} fail={fail} have={have}",
                    flush=True,
                )
        if not stopped_by_cap and have[lid] < target and pi >= len(pool):
            print(
                f"[warn] 类 {lid} 标注池已用尽，当前 {have[lid]}/{target}（大量链接失效时常见）",
                flush=True,
            )

    shortfall = {lid: max(0, target - have[lid]) for lid in (0, 1, 2, 3)}

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(
            {
                "total_candidates": len(items),
                "existing_counts_before": existing_counts,
                "needed_before": needed,
                "have_after": have,
                "shortfall_vs_target": shortfall,
                "target_per_class": target,
                "attempted": attempt_idx,
                "ok": ok,
                "fail": fail,
                "ok_by_label": ok_by_label,
                "fail_by_label": fail_by_label,
                "max_filesize_mb": args.max_filesize_mb,
                "cookies": str(cookie_file) if cookie_file else None,
                "rows": rows,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "total_candidates": len(items),
                "attempted": attempt_idx,
                "have_after": have,
                "shortfall_vs_target": shortfall,
                "ok": ok,
                "fail": fail,
                "ok_by_label": ok_by_label,
                "fail_by_label": fail_by_label,
                "report": str(args.report),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
