"""
按 manifest 为每条样本缓存 BLIP-ITM / Chinese-CLIP 侧车向量（不写回大体积 feature .pt）。

输出：`--blip-dir` 下 `{video_id}.pt`，内容为 float32 向量 [out_dim]。
训练：`training/am3_strong_train.py --blip-cache-dir ...`

- 断点续跑：已存在 `.pt` 则跳过；`--force` 覆盖旧文件（换模型/池化后必用）。
- 多帧：`--max-encode-frames`>1 时对多关键帧向量算术均值后再保存，通常比单帧稳。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from tqdm import tqdm

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from preprocessing.blip_align import load_blip_encoder
from preprocessing.video_io import extract_keyframes


def main() -> None:
    ap = argparse.ArgumentParser(description="缓存 BLIP-ITM / Chinese-CLIP 侧车向量")
    ap.add_argument("--manifest", type=Path, default=Path("data/processed_asr_ocr_full/manifest_deduped.jsonl"))
    ap.add_argument("--video-root", type=Path, default=Path("video"))
    ap.add_argument("--blip-dir", type=Path, default=Path("data/blip_cache"))
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument(
        "--model-name",
        type=str,
        default="Salesforce/blip-itm-base-coco",
        help="BLIP 推荐 blip-itm-base-coco；中文可 backend=chinese_clip",
    )
    ap.add_argument("--out-dim", type=int, default=256)
    ap.add_argument(
        "--backend",
        type=str,
        default="blip",
        choices=("blip", "chinese_clip"),
        help="blip: ITM 交叉注意力；chinese_clip: 中文 CLIP",
    )
    ap.add_argument(
        "--pooling",
        type=str,
        default="mean",
        choices=("cls", "mean"),
        help="仅 backend=blip（ITM）",
    )
    ap.add_argument(
        "--force",
        action="store_true",
        help="已存在同名 .pt 仍重算（换 blip-itm 后必须开启或删目录）",
    )
    ap.add_argument(
        "--max-encode-frames",
        type=int,
        default=2,
        help="每视频抽若干关键帧分别编码后取均值向量再写入",
    )
    ap.add_argument(
        "--skip-missing-video",
        action="store_true",
        help="rel_path 在 video-root 下不存在则静默跳过（不计入失败）",
    )
    ap.add_argument(
        "--only-existing-video",
        action="store_true",
        help="先过滤 manifest，仅保留磁盘上存在的视频再编码（全量时推荐，避免对缺失文件反复 exists）",
    )
    args = ap.parse_args()

    video_root = args.video_root.resolve()
    args.blip_dir.mkdir(parents=True, exist_ok=True)
    enc = load_blip_encoder(
        device=args.device,
        model_name=args.model_name,
        out_dim=args.out_dim,
        backend=args.backend,
        pooling=args.pooling,
    )

    rows: list[dict] = []
    with args.manifest.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            o = json.loads(s)
            if "error" in o or "video_id" not in o or "rel_path" not in o:
                continue
            rows.append(o)
    if args.max_samples is not None:
        rows = rows[: args.max_samples]
    if args.only_existing_video:
        rows = [o for o in rows if (video_root / o["rel_path"]).is_file()]

    n_ok = n_skip = n_err = n_skip_nv = 0
    mf = max(1, int(args.max_encode_frames))
    for o in tqdm(rows, desc="BLIP cache"):
        vid = o["video_id"]
        out_path = args.blip_dir / f"{vid}.pt"
        if out_path.exists() and not args.force:
            n_skip += 1
            continue
        vpath = (video_root / o["rel_path"]).resolve()
        if not vpath.is_file():
            if args.skip_missing_video:
                n_skip_nv += 1
            else:
                n_err += 1
            continue
        text = ""
        feat_path = o.get("feature_pt")
        if feat_path:
            fp = Path(feat_path)
            if fp.is_file():
                try:
                    payload = torch.load(fp, map_location="cpu", weights_only=False)
                    text = (payload.get("raw_text") or "")[:500]
                except Exception:
                    pass
        try:
            frames = extract_keyframes(vpath, fps_sample=0.5, max_frames=mf)
            if not frames:
                n_err += 1
                continue
            zs = []
            for fr in frames:
                zs.append(enc.encode_bgr_frame(fr, text).float())
            z = torch.stack(zs, dim=0).mean(dim=0)
            z = torch.nn.functional.normalize(z, dim=-1)
            torch.save(z.cpu(), out_path)
            n_ok += 1
        except Exception:
            n_err += 1

    print(
        f"完成: 新写入 {n_ok}, 跳过(已存在) {n_skip}, 无视频跳过 {n_skip_nv}, 失败 {n_err}, 目录 {args.blip_dir}"
    )


if __name__ == "__main__":
    main()
