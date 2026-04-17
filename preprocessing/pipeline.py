from __future__ import annotations

import hashlib
import json
import os
import shutil
import warnings
from dataclasses import dataclass
from pathlib import Path

import torch
from tqdm import tqdm

from preprocessing.features_audio import MelSpectrogramCNN, encode_audio_mel
from preprocessing.features_image import FrameEncoder, encode_video_frames
from preprocessing.bert_cache import BertEncoderCache
from preprocessing.features_text import LinearProjector
from preprocessing.labels import load_label_config, path_to_unified_id
from preprocessing.text_extract import TextExtractor
from preprocessing.video_io import center_roi_crop, extract_audio_wav, extract_keyframes, probe_video


@dataclass
class PreprocessConfig:
    video_root: Path
    output_dir: Path
    label_yaml: Path
    fps_sample: float = 0.9
    min_frames: int = 12
    max_frames: int = 48
    frame_sampling: str = "hybrid_lite"
    unified_dim: int = 512
    device: str = "cpu"
    use_bert: bool = True
    bert_model: str = "bert-base-chinese"
    enable_asr_ocr: bool = False
    asr_model: str = "base"
    asr_language: str = "zh"
    ocr_sample_step: int = 4
    max_videos: int | None = None
    # 仅处理相对 video_root 的路径匹配任一目录前缀（正斜杠），如 ("00_safe/MetaHarm",)；空则全量扫描
    path_prefixes: tuple[str, ...] | None = None
    # 与训练用 .pt 同一套 Mel/帧 CNN + 三投影权重；在线抽特征时必须指向 run_pipeline 产出目录下的同名文件
    encoder_ckpt: Path | None = None
    # 首次生成编码栈时的 torch 种子（未指定则用环境变量 PREPROCESS_STACK_SEED，默认 42）；加载 ckpt 时不使用
    encoder_init_seed: int | None = None
    _bert_cache: BertEncoderCache | None = None
    _text_extractor: TextExtractor | None = None


PREPROCESS_ENCODERS_NAME = "preprocess_encoders.pt"


def _video_id(rel: Path) -> str:
    h = hashlib.md5(str(rel).encode("utf-8")).hexdigest()
    return h[:16]


def _normalize_path_prefixes(raw: tuple[str, ...] | None) -> tuple[str, ...] | None:
    if not raw:
        return None
    out: list[str] = []
    for p in raw:
        s = p.strip().replace("\\", "/").strip("/")
        if s:
            out.append(s)
    return tuple(out) if out else None


def _rel_under_prefixes(rel: str, prefixes: tuple[str, ...]) -> bool:
    for p in prefixes:
        if rel == p or rel.startswith(p + "/"):
            return True
    return False


def _load_sidecar_text(video_path: Path) -> str:
    p = video_path.with_suffix(".txt")
    if p.exists():
        try:
            return p.read_text(encoding="utf-8", errors="ignore").strip()
        except OSError:
            return ""
    return ""


def _init_preprocess_models(cfg: PreprocessConfig, device: torch.device):
    mel = MelSpectrogramCNN(out_dim=128).to(device).eval()
    img = FrameEncoder(out_dim=128).to(device).eval()
    proj_t = LinearProjector(768, cfg.unified_dim).to(device).eval()
    proj_i = LinearProjector(128, cfg.unified_dim).to(device).eval()
    proj_a = LinearProjector(128, cfg.unified_dim).to(device).eval()
    return mel, img, proj_t, proj_i, proj_a


def save_preprocess_encoders(
    path: Path,
    mel: MelSpectrogramCNN,
    img_enc: FrameEncoder,
    proj_t: LinearProjector,
    proj_i: LinearProjector,
    proj_a: LinearProjector,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "mel": mel.state_dict(),
            "img": img_enc.state_dict(),
            "proj_t": proj_t.state_dict(),
            "proj_i": proj_i.state_dict(),
            "proj_a": proj_a.state_dict(),
        },
        path,
    )


def load_preprocess_encoders(path: Path, cfg: PreprocessConfig, device: torch.device):
    path = Path(path)
    blob = torch.load(path, map_location=device, weights_only=False)
    mel, img_enc, proj_t, proj_i, proj_a = _init_preprocess_models(cfg, device)
    mel.load_state_dict(blob["mel"])
    img_enc.load_state_dict(blob["img"])
    proj_t.load_state_dict(blob["proj_t"])
    proj_i.load_state_dict(blob["proj_i"])
    proj_a.load_state_dict(blob["proj_a"])
    return mel, img_enc, proj_t, proj_i, proj_a


def build_models(cfg: PreprocessConfig, device: torch.device, ckpt_path: Path | None = None):
    """
    若 ckpt_path 存在则加载与离线 manifest 一致的编码栈；否则按固定种子初始化（便于复现，且与保存的 ckpt 一致）。
    """
    if ckpt_path is not None and Path(ckpt_path).is_file():
        return load_preprocess_encoders(Path(ckpt_path), cfg, device)
    seed = cfg.encoder_init_seed
    if seed is None:
        try:
            seed = int(os.environ.get("PREPROCESS_STACK_SEED", "42"))
        except ValueError:
            seed = 42
    torch.manual_seed(seed)
    return _init_preprocess_models(cfg, device)


def process_one_video(
    video_path: Path,
    cfg: PreprocessConfig,
    label_cfg: dict,
    mel: MelSpectrogramCNN,
    img_enc: FrameEncoder,
    proj_t: LinearProjector,
    proj_i: LinearProjector,
    proj_a: LinearProjector,
    device: torch.device,
    label_override: tuple[int, str] | None = None,
) -> dict:
    rel = video_path.relative_to(cfg.video_root)
    vid = _video_id(rel)
    if label_override is not None:
        label_id, label_name = int(label_override[0]), str(label_override[1])
    else:
        label_id, label_name = path_to_unified_id(video_path, cfg.video_root, label_cfg)

    meta = probe_video(video_path)
    frames = extract_keyframes(
        video_path,
        fps_sample=cfg.fps_sample,
        min_frames=cfg.min_frames,
        max_frames=cfg.max_frames,
        sampling=cfg.frame_sampling,
    )
    wav_path = extract_audio_wav(video_path)
    try:
        text_raw = _load_sidecar_text(video_path)
        if not text_raw and cfg.enable_asr_ocr:
            if cfg._text_extractor is None:
                cfg._text_extractor = TextExtractor(
                    asr_model=cfg.asr_model,
                    asr_language=cfg.asr_language,
                    use_gpu=(str(device).startswith("cuda")),
                    ocr_sample_step=cfg.ocr_sample_step,
                )
            text_raw = cfg._text_extractor.extract_text(wav_path, frames)

        if cfg.use_bert and text_raw:
            if cfg._bert_cache is None:
                cfg._bert_cache = BertEncoderCache(cfg.bert_model, device)
            t768 = cfg._bert_cache.encode(text_raw)
        else:
            t768 = torch.zeros(768)

        a128 = encode_audio_mel(wav_path, mel, device)
        i128 = encode_video_frames(frames, img_enc, device, center_roi_crop)

        with torch.inference_mode():
            t512 = proj_t(t768.unsqueeze(0).to(device)).squeeze(0).cpu()
            i512 = proj_i(i128.unsqueeze(0).to(device)).squeeze(0).cpu()
            a512 = proj_a(a128.unsqueeze(0).to(device)).squeeze(0).cpu()
    finally:
        if wav_path is not None and wav_path.exists():
            try:
                wav_path.unlink()
            except OSError:
                pass

    feat_path = cfg.output_dir / "features" / f"{vid}.pt"
    feat_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "text": t512.clone(),
        "image": i512.clone(),
        "audio": a512.clone(),
        "label_id": label_id,
        "label_name": label_name,
        "rel_path": str(rel).replace("\\", "/"),
        "meta": meta,
    }
    if text_raw:
        payload["raw_text"] = text_raw[:4000]
    torch.save(payload, feat_path)

    record = {
        "video_id": vid,
        "rel_path": payload["rel_path"],
        "feature_pt": str(feat_path).replace("\\", "/"),
        "label_id": label_id,
        "label_name": label_name,
        "text_sidecar": bool(text_raw),
        "text_len": len(text_raw),
    }
    return record


# 不参与抽帧的目录名（工具仓库、无视频素材等）
_SKIP_WALK_DIR_NAMES = frozenset(
    {
        "Sensitive-Video-Dataset-main",
        ".git",
        "__pycache__",
        ".venv",
        "node_modules",
    }
)


def iter_videos(root: Path):
    exts = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
    root = root.resolve()
    for dirpath, dirnames, files in os.walk(root, topdown=True):
        dirnames[:] = [d for d in dirnames if d not in _SKIP_WALK_DIR_NAMES]
        for name in files:
            if Path(name).suffix.lower() in exts:
                yield Path(dirpath) / name


def _resolve_stack_ckpt_for_run(cfg: PreprocessConfig) -> tuple[Path | None, str]:
    """
    返回 (加载路径, 来源)。
    优先使用 output_dir 下已有栈；否则使用 cfg.encoder_ckpt（与历史训练 manifest 对齐）。
    """
    local = cfg.output_dir / PREPROCESS_ENCODERS_NAME
    if local.is_file():
        return local, "output_dir"
    if cfg.encoder_ckpt is not None:
        ext = Path(cfg.encoder_ckpt).resolve()
        if ext.is_file():
            return ext, "encoder_ckpt"
    return None, "none"


def run_pipeline(cfg: PreprocessConfig) -> Path:
    cfg.video_root = cfg.video_root.resolve()
    cfg.output_dir = cfg.output_dir.resolve()
    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    label_cfg = load_label_config(cfg.label_yaml)
    device = torch.device(cfg.device)

    stack_ckpt = cfg.output_dir / PREPROCESS_ENCODERS_NAME
    load_path, load_src = _resolve_stack_ckpt_for_run(cfg)
    loaded_stack = load_path is not None
    mel, img_enc, proj_t, proj_i, proj_a = build_models(cfg, device, ckpt_path=load_path)

    manifest_path = cfg.output_dir / "manifest.jsonl"
    processed_rel_paths: set[str] = set()
    if manifest_path.exists():
        with manifest_path.open("r", encoding="utf-8") as rf:
            for line in rf:
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if item.get("error"):
                    continue
                rel = item.get("rel_path")
                feat = item.get("feature_pt")
                if not isinstance(rel, str) or not rel:
                    continue
                if isinstance(feat, str) and Path(feat).is_file():
                    processed_rel_paths.add(rel)
                # 有 manifest 行但 .pt 丢失：视为未完成，下次会重跑

    norm_pfx = _normalize_path_prefixes(cfg.path_prefixes)

    videos = []
    for vp in iter_videos(cfg.video_root):
        rel = str(vp.relative_to(cfg.video_root)).replace("\\", "/")
        if rel in processed_rel_paths:
            continue
        if norm_pfx is not None and not _rel_under_prefixes(rel, norm_pfx):
            continue
        videos.append(vp)
        if cfg.max_videos is not None and len(videos) >= cfg.max_videos:
            break

    print(
        f"[preprocess] 待处理 {len(videos)} 条（已跳过 manifest 中且特征文件仍存在的条目）",
        flush=True,
    )
    if norm_pfx is not None:
        print(f"[preprocess] 路径前缀: {norm_pfx}", flush=True)

    with manifest_path.open("a", encoding="utf-8") as mf:
        for vp in tqdm(videos, desc="预处理"):
            try:
                rec = process_one_video(
                    vp,
                    cfg,
                    label_cfg,
                    mel,
                    img_enc,
                    proj_t,
                    proj_i,
                    proj_a,
                    device,
                )
                mf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                mf.flush()
            except Exception as e:
                err_line = {
                    "error": str(e),
                    "path": str(vp).replace("\\", "/"),
                }
                mf.write(json.dumps(err_line, ensure_ascii=False) + "\n")
                mf.flush()

    if not loaded_stack and videos:
        save_preprocess_encoders(stack_ckpt, mel, img_enc, proj_t, proj_i, proj_a)
    elif load_src == "encoder_ckpt" and videos and load_path is not None and not stack_ckpt.is_file():
        shutil.copy2(load_path, stack_ckpt)

    return manifest_path


def _label_name_for_id(label_cfg: dict, unified_id: int) -> str:
    for c in label_cfg.get("unified_classes", []) or []:
        if isinstance(c, dict) and int(c.get("id", -1)) == unified_id:
            return str(c.get("name", "safe"))
    return "safe"


def run_single_video_encode(
    video_path: Path,
    cfg: PreprocessConfig,
    *,
    label_override_id: int | None = None,
) -> dict:
    """
    仅处理一条视频，写入 cfg.output_dir/features/{video_id}.pt，返回与 manifest 行一致的 dict。
    用于上传后在线抽特征（不参与 run_pipeline 的增量跳过逻辑）。
    """
    cfg.video_root = cfg.video_root.resolve()
    cfg.output_dir = cfg.output_dir.resolve()
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    label_cfg = load_label_config(cfg.label_yaml)
    device = torch.device(cfg.device)
    ckpt = Path(cfg.encoder_ckpt) if cfg.encoder_ckpt is not None else None
    load_path = ckpt if ckpt is not None and ckpt.is_file() else None
    if ckpt is not None and load_path is None:
        warnings.warn(
            f"encoder_ckpt 文件不存在，将使用随机编码栈（与训练 .pt 不一致，推理不可靠）: {ckpt}",
            stacklevel=2,
        )
    elif ckpt is None:
        warnings.warn(
            "未配置 encoder_ckpt：在线抽特征使用随机 Mel/图像 CNN 与投影层，与训练 manifest 特征空间不一致，"
            "推理结果可能任意类别。请在 PreprocessConfig.encoder_ckpt 指向 run_pipeline 生成的 "
            f"{PREPROCESS_ENCODERS_NAME}。",
            stacklevel=2,
        )
    mel, img_enc, proj_t, proj_i, proj_a = build_models(cfg, device, ckpt_path=load_path)
    override: tuple[int, str] | None = None
    if label_override_id is not None:
        lid = int(label_override_id)
        override = (lid, _label_name_for_id(label_cfg, lid))
    return process_one_video(
        video_path.resolve(),
        cfg,
        label_cfg,
        mel,
        img_enc,
        proj_t,
        proj_i,
        proj_a,
        device,
        label_override=override,
    )
