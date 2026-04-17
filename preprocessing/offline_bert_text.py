"""
仅更新特征文件中的 text 向量（512 维）：BERT([CLS] 768) + 固定随机种子投影层。

文本来源（按 --source）：
  auto   — 优先 .pt 内 raw_text，其次视频旁 .txt，若仍无且开启 --recapture-text 则再跑 ASR+OCR
  pt     — 仅 .pt 的 raw_text
  sidecar— 仅 视频同目录同名 .txt
  recapture — 每条都 ASR+OCR（最慢）

说明：投影层与预处理流水线里一样是随机初始化；本脚本用固定 seed=42 生成，
      与「当初生成 image/audio 时」的投影权重不一定相同，但便于全库统一、后续训练可适配。

断点续跑：成功写回 .pt 后会设置 offline_text_applied=True。默认跳过已带该标记的文件；
      全量重算请加 --force。（勿仅用 raw_text 判断：预处理阶段也可能写入 raw_text 但未跑本脚本 BERT。）
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import torch
from tqdm import tqdm

from preprocessing.bert_cache import BertEncoderCache
from preprocessing.features_text import LinearProjector
from preprocessing.text_extract import TextExtractor
from preprocessing.video_io import extract_audio_wav, extract_keyframes


def _resolve_text(
    source: str,
    video_path: Path,
    payload: dict,
    extractor: TextExtractor | None,
    recapture: bool,
) -> str:
    if source in ("auto", "pt"):
        t = (payload.get("raw_text") or "").strip()
        if t:
            return t
        if source == "pt":
            return ""
    if source in ("auto", "sidecar"):
        p = video_path.with_suffix(".txt")
        if p.exists():
            try:
                t = p.read_text(encoding="utf-8", errors="ignore").strip()
                if t:
                    return t
            except OSError:
                pass
        if source == "sidecar":
            return ""
    if source == "recapture" or (source == "auto" and recapture and extractor is not None):
        wav = extract_audio_wav(video_path)
        try:
            frames = extract_keyframes(video_path, fps_sample=1.0, max_frames=32)
            return extractor.extract_text(wav, frames) if extractor else ""
        finally:
            if wav is not None and wav.exists():
                try:
                    wav.unlink()
                except OSError:
                    pass
    return ""


def main() -> None:
    ap = argparse.ArgumentParser(description="离线 BERT：只更新 .pt 中的 text 向量")
    ap.add_argument("--manifest", type=Path, default=Path("data/processed_asr_ocr_full/manifest.jsonl"))
    ap.add_argument("--video-root", type=Path, default=Path("video"))
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--bert-model", type=str, default="bert-base-chinese")
    ap.add_argument("--source", type=str, default="auto", choices=["auto", "pt", "sidecar", "recapture"])
    ap.add_argument(
        "--recapture-text",
        action="store_true",
        help="auto 模式下若仍无文本则 ASR+OCR（慢，与预处理相当）",
    )
    ap.add_argument("--asr-model", type=str, default="base")
    ap.add_argument("--asr-language", type=str, default="zh")
    ap.add_argument("--ocr-sample-step", type=int, default=4)
    ap.add_argument("--proj-seed", type=int, default=42, help="Linear(768->512) 随机种子，保证可复现")
    ap.add_argument("--save-raw-text", action="store_true", help="写回 .pt 时保存 raw_text 供下次纯离线")
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument(
        "--force",
        action="store_true",
        help="忽略断点标记，对所有样本重算 ASR/OCR（若启用）与 BERT",
    )
    ap.add_argument(
        "--hf-endpoint",
        type=str,
        default="",
        help="HuggingFace 下载端点；留空且未设置环境变量 HF_ENDPOINT 时默认使用 https://hf-mirror.com",
    )
    ap.add_argument(
        "--no-hf-mirror",
        action="store_true",
        help="不自动设置镜像（仅用环境变量或官方 huggingface.co）",
    )
    args = ap.parse_args()

    if args.hf_endpoint:
        os.environ["HF_ENDPOINT"] = args.hf_endpoint
    elif not args.no_hf_mirror and not os.environ.get("HF_ENDPOINT"):
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "300")

    device = torch.device(args.device)
    random.seed(args.proj_seed)
    torch.manual_seed(args.proj_seed)

    proj = LinearProjector(768, 512).to(device).eval()
    bert = BertEncoderCache(args.bert_model, device)

    extractor: TextExtractor | None = None
    if args.source == "recapture" or args.recapture_text:
        extractor = TextExtractor(
            asr_model=args.asr_model,
            asr_language=args.asr_language,
            use_gpu=str(device).startswith("cuda"),
            ocr_sample_step=args.ocr_sample_step,
        )

    video_root = args.video_root.resolve()
    n_ok = n_empty = n_err = n_skip = 0

    rows: list[dict] = []
    with args.manifest.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                o = json.loads(s)
            except json.JSONDecodeError:
                n_err += 1
                continue
            if "error" in o or "feature_pt" not in o or "rel_path" not in o:
                continue
            rows.append(o)

    if args.max_samples is not None:
        rows = rows[: args.max_samples]

    for o in tqdm(rows, desc="离线BERT"):
        feat_path = Path(o["feature_pt"])
        rel = o["rel_path"]
        video_path = (video_root / rel).resolve()
        if not feat_path.exists():
            n_err += 1
            continue
        try:
            payload = torch.load(feat_path, map_location="cpu", weights_only=False)
        except Exception:
            n_err += 1
            continue

        if not args.force and payload.get("offline_text_applied") is True:
            n_skip += 1
            continue

        text_raw = _resolve_text(args.source, video_path, payload, extractor, args.recapture_text)
        if not text_raw.strip():
            n_empty += 1
            t768 = torch.zeros(768)
        else:
            t768 = bert.encode(text_raw)
            n_ok += 1

        with torch.inference_mode():
            t512 = proj(t768.unsqueeze(0).to(device)).squeeze(0).cpu()

        payload["text"] = t512.clone()
        if args.save_raw_text and text_raw.strip():
            payload["raw_text"] = text_raw[:4000]
        payload["offline_text_applied"] = True

        try:
            torch.save(payload, feat_path)
        except Exception:
            n_err += 1

    print(
        f"完成: 有文本并编码 {n_ok}, 空文本(零向量) {n_empty}, "
        f"断点跳过 {n_skip}, 失败 {n_err}"
    )


if __name__ == "__main__":
    main()
