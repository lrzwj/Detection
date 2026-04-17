#!/usr/bin/env python3
"""
1) 将 data/blip_cache 中已有 .pt 合并到目标目录（仅补缺，不覆盖）。
2) 按 manifest 对目标目录增量补全 BLIP 侧车（不 --force）。
3) 训练 AM3 Strong（blip-as-token），输出报告。

用法（项目根）:
  python scripts/blip_fill_then_strong_train.py
  python scripts/blip_fill_then_strong_train.py --device cuda --epochs 15
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _sync_pt(src: Path, dst: Path) -> int:
    if not src.is_dir():
        return 0
    dst.mkdir(parents=True, exist_ok=True)
    n = 0
    for f in src.glob("*.pt"):
        out = dst / f.name
        if not out.is_file():
            shutil.copy2(f, out)
            n += 1
    return n


def _run_cache(args: argparse.Namespace) -> int:
    cmd = [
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
        "--only-existing-video",
        "--skip-missing-video",
    ]
    print("==> BLIP cache (incremental):", " ".join(cmd), flush=True)
    return subprocess.run(cmd, cwd=str(ROOT)).returncode


def _run_strong(args: argparse.Namespace) -> int:
    cmd = [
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
        "--blip-as-token",
        "--device",
        args.device,
        "--epochs",
        str(args.epochs),
        "--batch-size",
        str(args.batch_size),
        "--use-class-weight",
    ]
    print("==> AM3 Strong:", " ".join(cmd), flush=True)
    return subprocess.run(cmd, cwd=str(ROOT)).returncode


def _print_compare(lite_path: Path, strong_path: Path) -> None:
    if not lite_path.is_file() or not strong_path.is_file():
        print("[compare] 缺少报告文件，跳过对比", flush=True)
        return
    lite = json.loads(lite_path.read_text(encoding="utf-8"))
    strong = json.loads(strong_path.read_text(encoding="utf-8"))
    print("\n=== Lite vs Strong（测试集）===", flush=True)
    print(
        f"  test_acc:  lite={lite.get('test_acc')}  strong={strong.get('test_acc')}",
        flush=True,
    )
    print(
        f"  test_recall_macro:  lite={lite.get('test_recall_macro')}  strong={strong.get('test_recall_macro')}",
        flush=True,
    )
    lp, sp = lite.get("test_per_class") or {}, strong.get("test_per_class") or {}
    for k in ("0", "1", "2", "3", "4"):
        a, b = lp.get(k, {}), sp.get(k, {})
        print(
            f"  class {k} F1:  lite={a.get('f1')}  strong={b.get('f1')}  "
            f"(P={b.get('precision')} R={b.get('recall')} support={b.get('support')})",
            flush=True,
        )


def main() -> int:
    ap = argparse.ArgumentParser(description="合并 BLIP 缓存 → 增量补全 → Strong 训练 → 对比 Lite")
    ap.add_argument("--manifest", type=Path, default=ROOT / "data/processed_asr_ocr_full/manifest_clean.jsonl")
    ap.add_argument("--video-root", type=Path, default=ROOT / "video")
    ap.add_argument("--blip-dir", type=Path, default=ROOT / "data/blip_cache_asr_full")
    ap.add_argument("--merge-from", type=Path, default=ROOT / "data/blip_cache", help="合并已有侧车到此目录（补缺）")
    ap.add_argument("--train-jsonl", type=Path, default=ROOT / "data/processed_asr_ocr_full/train.jsonl")
    ap.add_argument("--val-jsonl", type=Path, default=ROOT / "data/processed_asr_ocr_full/val.jsonl")
    ap.add_argument("--test-jsonl", type=Path, default=ROOT / "data/processed_asr_ocr_full/test.jsonl")
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "data/processed_asr_ocr_full/am3_strong_blipfull",
        help="Strong 输出目录（与旧 am3_strong_itm 区分）",
    )
    ap.add_argument("--lite-report", type=Path, default=ROOT / "data/processed_asr_ocr_full/am3_lite_incremental/am3_report.json")
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-encode-frames", type=int, default=2)
    args = ap.parse_args()

    n = _sync_pt(args.merge_from, args.blip_dir)
    print(f"[merge] 从 {args.merge_from} 合并到 {args.blip_dir}: 新增 {n} 个 .pt", flush=True)

    rc = _run_cache(args)
    if rc != 0:
        return rc

    rc = _run_strong(args)
    if rc != 0:
        return rc

    strong_report = args.out_dir / "am3_strong_report.json"
    _print_compare(args.lite_report, strong_report)
    print(f"\nStrong 报告: {strong_report}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
