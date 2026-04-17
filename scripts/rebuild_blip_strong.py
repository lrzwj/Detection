#!/usr/bin/env python3
"""
一键：按当前 manifest 重建 BLIP-ITM 侧车缓存（可选多帧均值），再训练 AM3 Strong。

用法（项目根）:
  python scripts/rebuild_blip_strong.py
  python scripts/rebuild_blip_strong.py --max-samples 500 --epochs 12
  python scripts/rebuild_blip_strong.py --force --blip-as-token

说明：manifest 中 rel_path 若本地无视频则无法写侧车，训练时该样本侧车为 0（与 inferencer 未命中缓存一致）。
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description="重建 BLIP 缓存 + AM3 Strong")
    ap.add_argument("--manifest", type=Path, default=ROOT / "data/processed_asr_ocr_full/manifest_deduped.jsonl")
    ap.add_argument("--video-root", type=Path, default=ROOT / "video")
    ap.add_argument("--blip-dir", type=Path, default=ROOT / "data/blip_cache")
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--force", action="store_true", help="覆盖已有 .pt")
    ap.add_argument(
        "--include-missing-manifest",
        action="store_true",
        help="不过滤 manifest（会对大量无本地文件的行计数失败；默认只编码磁盘上存在的视频）",
    )
    ap.add_argument("--max-encode-frames", type=int, default=2)
    ap.add_argument("--no-train", action="store_true", help="只跑缓存")
    ap.add_argument("--train-jsonl", type=Path, default=ROOT / "data/processed_asr_dedup/train.jsonl")
    ap.add_argument("--val-jsonl", type=Path, default=ROOT / "data/processed_asr_dedup/val.jsonl")
    ap.add_argument("--test-jsonl", type=Path, default=ROOT / "data/processed_asr_dedup/test.jsonl")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data/processed_asr_dedup/am3_strong_itm")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument(
        "--late-concat-blip",
        action="store_true",
        help="侧车在 Encoder 之后拼接（旧式）；默认使用 --blip-as-token（第 4 token）",
    )
    args = ap.parse_args()

    cache_cmd = [
        sys.executable,
        str(ROOT / "preprocessing" / "cache_blip_manifest.py"),
        "--manifest",
        str(args.manifest),
        "--video-root",
        str(args.video_root),
        "--blip-dir",
        str(args.blip_dir),
        "--device",
        args.device,
        "--max-encode-frames",
        str(args.max_encode_frames),
    ]
    if args.max_samples is not None:
        cache_cmd += ["--max-samples", str(args.max_samples)]
    if args.force:
        cache_cmd.append("--force")
    if not args.include_missing_manifest:
        cache_cmd.append("--only-existing-video")

    print("==> BLIP cache:", " ".join(cache_cmd))
    r = subprocess.run(cache_cmd, cwd=str(ROOT))
    if r.returncode != 0:
        sys.exit(r.returncode)

    if args.no_train:
        print("==> 跳过训练（--no-train）")
        return

    train_cmd = [
        sys.executable,
        str(ROOT / "training" / "am3_strong_train.py"),
        "--train-jsonl",
        str(args.train_jsonl),
        "--val-jsonl",
        str(args.val_jsonl),
        "--test-jsonl",
        str(args.test_jsonl),
        "--out-dir",
        str(args.out_dir),
        "--blip-cache-dir",
        str(args.blip_dir),
        "--device",
        args.device,
        "--epochs",
        str(args.epochs),
        "--batch-size",
        str(args.batch_size),
        "--use-class-weight",
    ]
    if not args.late_concat_blip:
        train_cmd.append("--blip-as-token")

    print("==> AM3 Strong:", " ".join(train_cmd))
    r2 = subprocess.run(train_cmd, cwd=str(ROOT))
    sys.exit(r2.returncode)


if __name__ == "__main__":
    main()
