from __future__ import annotations

import argparse
from pathlib import Path

import torch

from preprocessing.pipeline import (
    PREPROCESS_ENCODERS_NAME,
    PreprocessConfig,
    _init_preprocess_models,
    run_pipeline,
    save_preprocess_encoders,
)


def main():
    root = Path(__file__).resolve().parent.parent
    default_video = root / "video"
    default_out = root / "data" / "processed"
    default_yaml = Path(__file__).resolve().parent / "config" / "label_mapping.yaml"

    ap = argparse.ArgumentParser(description="多模态视频预处理（抽帧/梅尔谱/BERT/标签映射）")
    ap.add_argument(
        "--init-encoders-only",
        action="store_true",
        help=f"仅在 output 目录生成 {PREPROCESS_ENCODERS_NAME}（固定种子后需在同目录跑完整预处理，勿与旧 .pt 混用）",
    )
    ap.add_argument("--encoder-seed", type=int, default=42, help="配合 --init-encoders-only：初始化随机种子")
    ap.add_argument(
        "--force-encoder-ckpt",
        action="store_true",
        help="已存在 preprocess_encoders.pt 时仍覆盖（慎用）",
    )
    ap.add_argument("--video-root", type=Path, default=default_video, help="视频根目录")
    ap.add_argument("--output", type=Path, default=default_out, help="输出目录（manifest + features/）")
    ap.add_argument("--label-config", type=Path, default=default_yaml, help="label_mapping.yaml 路径")
    ap.add_argument("--fps", type=float, default=0.9, help="关键帧采样：约 N 帧/秒（短视频推荐 0.8~1.0）")
    ap.add_argument("--min-frames", type=int, default=12, help="每条视频最少抽取帧数（短视频默认 12）")
    ap.add_argument("--max-frames", type=int, default=48, help="每条视频最多抽取帧数（短视频默认上限 48）")
    ap.add_argument(
        "--frame-sampling",
        type=str,
        default="hybrid_lite",
        choices=("hybrid_lite", "keyframe", "uniform"),
        help="抽帧策略：hybrid_lite(关键变化+均匀覆盖) / keyframe / uniform",
    )
    ap.add_argument("--device", type=str, default="cpu", help="cuda 或 cpu")
    ap.add_argument("--no-bert", action="store_true", help="跳过 BERT，仅侧栏 .txt 也不编码（文本向量为零）")
    ap.add_argument("--bert-model", type=str, default="bert-base-chinese")
    ap.add_argument("--enable-asr-ocr", action="store_true", help="启用 ASR+OCR 自动文本提取")
    ap.add_argument("--asr-model", type=str, default="base", help="whisper 模型名：tiny/base/small/...")
    ap.add_argument("--asr-language", type=str, default="zh", help="ASR 语言，如 zh/en")
    ap.add_argument("--ocr-sample-step", type=int, default=4, help="OCR 抽帧步长（每 N 帧识别一次）")
    ap.add_argument("--max-videos", type=int, default=None, help="仅处理前 N 条（调试）")
    ap.add_argument(
        "--rel-prefix",
        type=str,
        default="",
        help="只处理相对 video-root 的路径：逗号分隔前缀，如 00_safe/MetaHarm,03_harmful/MetaHarm；空则全量",
    )
    ap.add_argument(
        "--encoder-ckpt",
        type=Path,
        default=None,
        help="若 output 下尚无 preprocess_encoders.pt，从此路径加载（与已有训练特征空间对齐）",
    )
    args = ap.parse_args()

    path_prefixes: tuple[str, ...] | None = None
    if args.rel_prefix.strip():
        path_prefixes = tuple(p.strip() for p in args.rel_prefix.split(",") if p.strip())

    out_dir = args.output.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / PREPROCESS_ENCODERS_NAME

    if args.init_encoders_only:
        if ckpt_path.is_file() and not args.force_encoder_ckpt:
            raise SystemExit(f"已存在 {ckpt_path}，若需覆盖请加 --force-encoder-ckpt")
        torch.manual_seed(args.encoder_seed)
        cfg = PreprocessConfig(
            video_root=args.video_root.resolve(),
            output_dir=out_dir,
            label_yaml=args.label_config.resolve(),
            fps_sample=args.fps,
            min_frames=args.min_frames,
            max_frames=args.max_frames,
            frame_sampling=args.frame_sampling,
            device=args.device,
            use_bert=not args.no_bert,
            bert_model=args.bert_model,
            enable_asr_ocr=args.enable_asr_ocr,
            asr_model=args.asr_model,
            asr_language=args.asr_language,
            ocr_sample_step=args.ocr_sample_step,
            max_videos=args.max_videos,
            path_prefixes=path_prefixes,
            encoder_ckpt=args.encoder_ckpt.resolve() if args.encoder_ckpt else None,
        )
        device = torch.device(args.device)
        mel, img_enc, proj_t, proj_i, proj_a = _init_preprocess_models(cfg, device)
        save_preprocess_encoders(ckpt_path, mel, img_enc, proj_t, proj_i, proj_a)
        print(f"已写入编码栈权重: {ckpt_path}（seed={args.encoder_seed}）")
        print("下一步：对本目录运行完整预处理（勿改 output），再训练模型；审核服务需指向该 ckpt。")
        return

    cfg = PreprocessConfig(
        video_root=args.video_root,
        output_dir=args.output,
        label_yaml=args.label_config,
        fps_sample=args.fps,
        min_frames=args.min_frames,
        max_frames=args.max_frames,
        frame_sampling=args.frame_sampling,
        device=args.device,
        use_bert=not args.no_bert,
        bert_model=args.bert_model,
        enable_asr_ocr=args.enable_asr_ocr,
        asr_model=args.asr_model,
        asr_language=args.asr_language,
        ocr_sample_step=args.ocr_sample_step,
        max_videos=args.max_videos,
        path_prefixes=path_prefixes,
        encoder_ckpt=args.encoder_ckpt.resolve() if args.encoder_ckpt else None,
    )
    mp = run_pipeline(cfg)
    print(f"完成。清单: {mp}")
    stack = cfg.output_dir / PREPROCESS_ENCODERS_NAME
    if stack.is_file():
        print(f"编码栈权重: {stack}（上传抽特征时请让 AUDIT_PREPROCESS_ENCODER_CKPT 指向此文件）")


if __name__ == "__main__":
    main()
