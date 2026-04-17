"""统计 processed_asr_ocr_full/features 中 offline_text_applied 比例。"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from tqdm import tqdm


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features-dir", type=Path, default=Path("data/processed_asr_ocr_full/features"))
    args = ap.parse_args()
    fs = sorted(args.features_dir.glob("*.pt"))
    if not fs:
        print("未找到 .pt 文件")
        return
    ok = 0
    for p in tqdm(fs, desc="扫描"):
        try:
            d = torch.load(p, map_location="cpu", weights_only=False)
            if d.get("offline_text_applied") is True:
                ok += 1
        except Exception:
            pass
    n = len(fs)
    print(f"总数: {n}, 已完成离线BERT标记: {ok}, 比例: {ok / n:.4f}")


if __name__ == "__main__":
    main()
