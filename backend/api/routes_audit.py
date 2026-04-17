"""审核 API：特征预测 + 规则库查询 + 简单前端入口。"""

from __future__ import annotations

import hashlib
import json
import csv
import os
import sys
import threading
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from io import StringIO

import torch
from flask import Blueprint, current_app, jsonify, request, send_from_directory
from flask_jwt_extended import get_jwt, get_jwt_identity, jwt_required
from werkzeug.utils import secure_filename

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None

from extensions import db
from models.video_upload import UploadSession, VideoUpload
from services.inferencer import load_model, predict_features
from services.deepseek_enrich import merge_aux_with_deepseek
from services.rules_engine import apply_rules, load_rules
from services.manifest_lookup import lookup_feature_meta, parse_manifest_path_list
from services.timeline_risk import build_timeline
from services.user_display_scores import build_friendly_categories, merge_hit_labels

bp = Blueprint("audit", __name__, url_prefix="/api/audit")

_MODEL_CACHE: dict[str, torch.nn.Module] = {}
_device = None
# 多线程 WSGI 下共享一份模型，前向互斥（请求不密时几乎不排队）。
INFERENCE_LOCK = threading.RLock()
# 单视频抽特征（BERT 等）与推理互斥，避免 CPU/GPU 同时打满。
ENCODE_LOCK = threading.RLock()
BLIP_TASK_LOCK = threading.RLock()
BLIP_TASKS: dict[str, dict] = {}
BLIP_EXECUTOR = ThreadPoolExecutor(
    max_workers=max(1, int(os.getenv("AUDIT_BLIP_MAX_WORKERS", "2"))),
    thread_name_prefix="blip-cache",
)
_BLIP_ENCODER = None
_BLIP_ENCODER_KEY = ""


def _detection_root() -> Path:
    return Path(current_app.config.get("DETECTION_ROOT", Path(__file__).resolve().parents[2])).resolve()


def _probe_duration_sec(path: Path) -> float | None:
    if cv2 is None:
        return None
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        return None
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    n = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
    cap.release()
    if fps <= 0.0 or n <= 0.0:
        return None
    return n / fps


def _upload_time_limits() -> tuple[int, int]:
    rec = int(current_app.config.get("AUDIT_UPLOAD_RECOMMENDED_MAX_SEC", 180))
    hard = int(current_app.config.get("AUDIT_UPLOAD_HARD_MAX_SEC", 600))
    rec = max(30, rec)
    hard = max(rec, hard)
    return rec, hard


def _long_video_soft_degrade(duration_sec: float | None) -> dict | None:
    if duration_sec is None or duration_sec <= 0:
        return None
    if not bool(current_app.config.get("AUDIT_LONG_VIDEO_SOFT_DEGRADE_ENABLED", True)):
        return None
    rec_sec, _ = _upload_time_limits()
    if duration_sec <= float(rec_sec):
        return None
    fps_cap = float(current_app.config.get("AUDIT_LONG_VIDEO_FPS_SAMPLE", 0.55))
    max_cap = int(current_app.config.get("AUDIT_LONG_VIDEO_MAX_FRAMES", 24))
    min_cap = int(current_app.config.get("AUDIT_LONG_VIDEO_MIN_FRAMES", 10))
    fps_cap = max(0.1, fps_cap)
    max_cap = max(8, max_cap)
    min_cap = max(4, min(min_cap, max_cap))
    return {
        "enabled": True,
        "triggered": True,
        "duration_sec": round(float(duration_sec), 2),
        "threshold_sec": rec_sec,
        "fps_sample_cap": fps_cap,
        "max_frames_cap": max_cap,
        "min_frames_cap": min_cap,
    }


def _video_id_from_rel(rel: str) -> str:
    rel_norm = (rel or "").strip().replace("\\", "/")
    return hashlib.md5(rel_norm.encode("utf-8")).hexdigest()[:16]


def _blip_cache_dir_for_write(root: Path) -> Path:
    s = (current_app.config.get("AUDIT_BLIP_CACHE_DIR") or "").strip()
    if s:
        p = Path(s)
        p = p.resolve() if p.is_absolute() else (root / p).resolve()
    else:
        p = (root / "data" / "blip_cache").resolve()
    p.mkdir(parents=True, exist_ok=True)
    return p


def _get_blip_encoder(
    device: str,
    model_name: str,
    out_dim: int,
    root_for_sys_path: str,
    *,
    backend: str = "blip",
    pooling: str = "cls",
):
    global _BLIP_ENCODER, _BLIP_ENCODER_KEY
    key = f"{device}|{model_name}|{out_dim}|{backend}|{pooling}"
    with BLIP_TASK_LOCK:
        if _BLIP_ENCODER is None or _BLIP_ENCODER_KEY != key:
            if root_for_sys_path not in sys.path:
                sys.path.insert(0, root_for_sys_path)
            from preprocessing.blip_align import load_blip_encoder

            _BLIP_ENCODER = load_blip_encoder(
                device=device,
                model_name=model_name,
                out_dim=out_dim,
                backend=backend,
                pooling=pooling,
            )
            _BLIP_ENCODER_KEY = key
        return _BLIP_ENCODER


def _build_blip_cache_for_video(
    video_path: Path,
    cache_path: Path,
    *,
    root_for_sys_path: str,
    device: str,
    model_name: str,
    out_dim: int,
    fps_sample: float,
    max_frames: int,
    blip_backend: str = "blip",
    blip_pooling: str = "cls",
) -> dict:
    """后台任务：对单个视频抽侧车向量（BLIP 或 Chinese-CLIP）。"""
    if root_for_sys_path not in sys.path:
        sys.path.insert(0, root_for_sys_path)
    from preprocessing.video_io import extract_keyframes

    enc = _get_blip_encoder(
        device=device,
        model_name=model_name,
        out_dim=out_dim,
        root_for_sys_path=root_for_sys_path,
        backend=blip_backend,
        pooling=blip_pooling,
    )
    frames = extract_keyframes(video_path, fps_sample=fps_sample, max_frames=max_frames)
    if not frames:
        raise RuntimeError("no keyframes extracted")
    vecs = [enc.encode_bgr_frame(f, text=video_path.stem[:120]) for f in frames]
    z = torch.stack([v.float() for v in vecs], dim=0).mean(dim=0)
    z = torch.nn.functional.normalize(z, dim=-1)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(z.cpu(), cache_path)
    return {"frames_used": len(vecs), "vector_l2": float(z.norm().item()), "out_dim": int(z.numel())}


def _mark_blip_task_done(video_id: str, fut: Future) -> None:
    with BLIP_TASK_LOCK:
        st = BLIP_TASKS.get(video_id) or {"status": "pending", "video_id": video_id}
        try:
            meta = fut.result()
            st["status"] = "ready"
            st["meta"] = meta
            st["error"] = None
        except Exception as ex:  # noqa: BLE001
            st["status"] = "failed"
            st["error"] = str(ex)[:260]
        st.pop("future", None)
        BLIP_TASKS[video_id] = st


def _enqueue_blip_cache(saved_rel_path: str) -> dict:
    """
    上传后触发 BLIP 增量缓存：
    - 已存在缓存：ready
    - 正在任务中：pending
    - 新建任务：pending(queued)
    """
    root = _detection_root()
    rel = (saved_rel_path or "").strip().replace("\\", "/")
    if not rel:
        return {"status": "missing", "reason": "empty_saved_rel_path"}
    vp = (root / rel).resolve()
    try:
        vp.relative_to(root)
    except ValueError:
        return {"status": "missing", "reason": "path_outside_root"}
    if not vp.is_file():
        return {"status": "missing", "reason": "video_file_missing"}

    video_id = _video_id_from_rel(rel)
    cdir = _blip_cache_dir_for_write(root)
    cpath = (cdir / f"{video_id}.pt").resolve()
    if cpath.is_file():
        return {"status": "ready", "video_id": video_id, "cache_path": str(cpath).replace("\\", "/"), "cached": True}

    rsys = str(root)
    device = str(current_app.config.get("AUDIT_ENCODE_DEVICE", current_app.config.get("AUDIT_DEVICE", "cpu")))
    model_name = str(current_app.config.get("AUDIT_BLIP_MODEL_NAME", "Salesforce/blip-itm-base-coco"))
    out_dim = int(current_app.config.get("AUDIT_BLIP_OUT_DIM", 256))
    fps_sample = float(current_app.config.get("AUDIT_BLIP_FPS_SAMPLE", 0.5))
    max_frames = int(current_app.config.get("AUDIT_BLIP_MAX_FRAMES", 6))
    blip_backend = str(current_app.config.get("AUDIT_BLIP_BACKEND", "blip")).strip().lower() or "blip"
    blip_pooling = str(current_app.config.get("AUDIT_BLIP_POOLING", "cls")).strip().lower() or "cls"

    with BLIP_TASK_LOCK:
        old = BLIP_TASKS.get(video_id)
        if old and old.get("status") == "pending":
            return {"status": "pending", "video_id": video_id, "cache_path": str(cpath).replace("\\", "/"), "queued": False}
        fut = BLIP_EXECUTOR.submit(
            _build_blip_cache_for_video,
            vp,
            cpath,
            root_for_sys_path=rsys,
            device=device,
            model_name=model_name,
            out_dim=out_dim,
            fps_sample=fps_sample,
            max_frames=max_frames,
            blip_backend=blip_backend,
            blip_pooling=blip_pooling,
        )
        BLIP_TASKS[video_id] = {
            "status": "pending",
            "video_id": video_id,
            "cache_path": str(cpath).replace("\\", "/"),
            "future": fut,
        }
        fut.add_done_callback(lambda f, vid=video_id: _mark_blip_task_done(vid, f))
    return {"status": "pending", "video_id": video_id, "cache_path": str(cpath).replace("\\", "/"), "queued": True}


def _deepseek_cfg() -> dict:
    c = current_app.config
    return {
        "AUDIT_DEEPSEEK_ENABLED": c.get("AUDIT_DEEPSEEK_ENABLED", False),
        "DEEPSEEK_API_KEY": c.get("DEEPSEEK_API_KEY", "sk-a2dee0d31f9a4aae81d4ad349afce53d"),
        "DEEPSEEK_API_BASE": c.get("DEEPSEEK_API_BASE", "https://api.deepseek.com"),
        "DEEPSEEK_MODEL": c.get("DEEPSEEK_MODEL", "deepseek-chat"),
        "AUDIT_DEEPSEEK_TIMEOUT_SEC": c.get("AUDIT_DEEPSEEK_TIMEOUT_SEC", 12.0),
        "AUDIT_DEEPSEEK_MIN_CHARS": c.get("AUDIT_DEEPSEEK_MIN_CHARS", 15),
        "AUDIT_DEEPSEEK_MAX_CHARS": c.get("AUDIT_DEEPSEEK_MAX_CHARS", 3800),
        "AUDIT_DEEPSEEK_IN_BATCH": c.get("AUDIT_DEEPSEEK_IN_BATCH", False),
    }


def _client_skip_deepseek(data: dict | None) -> bool:
    if not isinstance(data, dict):
        return False
    v = data.get("use_deepseek")
    if v is None:
        return False
    return str(v).strip().lower() in ("0", "false", "no", "off")


def _finalize_audit_display(probs: list[float], ruled: dict) -> list:
    """写入 ruled['hit_labels']（含模型命中+扩展推演），返回统一标签条形图数据。"""
    ruled["hit_labels"] = merge_hit_labels(probs, ruled)
    return build_friendly_categories(probs, daily_scenarios=ruled.get("daily_scenarios"))


def _runtime_rule_overrides_from(data: dict) -> dict[str, float]:
    raw = data.get("rule_overrides")
    if not isinstance(raw, dict):
        return {}
    out: dict[str, float] = {}
    for k in ("ambiguous_margin", "daily_scenario_min_score", "min_confidence_delta"):
        if k not in raw:
            continue
        try:
            out[k] = float(raw[k])
        except (TypeError, ValueError):
            continue
    return out


def _preprocess_fact_sheet() -> dict[str, object]:
    
    return {
        "multimodal_audit_zh": (
            "审核主干为多模态：每个特征文件同时含 text / image / audio 各 512 维，AM3 在同一前向中联合三路与 Strong 时的 BLIP 侧车；"
            "字幕 NLI 与 YAML 规则仅作用于 AM3 输出之后，用于校准与业务策略，不替代音视频与画面融合。"
        ),
        "three_modalities": True,
        "unified_dim_per_modality": 512,
        "modalities": [
            {
                "name": "text",
                "zh": "文本",
                "steps_zh": "侧车 ASR/OCR 或 .txt → BERT-base-chinese 768 维句向量 → Linear → 512",
            },
            {
                "name": "image",
                "zh": "图像",
                "steps_zh": "FFmpeg/OpenCV 关键帧 → RoI 中心裁剪 → 轻量 CNN 128 维 → Linear → 512",
            },
            {
                "name": "audio",
                "zh": "音频",
                "steps_zh": "提取 wav → 梅尔频谱 + MelSpectrogramCNN 128 维 → Linear → 512",
            },
        ],
        "labels_zh": (
            "离线 batch：按 video 路径与 label_mapping.yaml 写入每条 .pt 的 label_id、label_name，供训练监督。"
            "用户上传在线抽特征：默认 label_id=0（safe）仅占位，推理类别完全由当前 AM3 权重 + 审核规则库决定。"
        ),
        "blip_zh": (
            "侧车默认使用 BLIP Image-Text Matching（blip-itm-base-coco）：文本 Transformer 以视觉 patch 为 "
            "encoder_hidden_states 做交叉注意力融合，再结合 ITM 匹配 logits 投影为固定维向量；"
            "可选 Chinese-CLIP。须与离线 cache_blip_manifest 使用同一模型与池化策略；Strong 可 --blip-as-token。"
        ),
        "am3_zh": (
            "AM3（Lite/Strong）为本仓库 training/am3_train.py、am3_strong_train.py 中的 PyTorch 融合分类网络，"
            "在 512×3 对齐特征（及 Strong 路径的 BLIP 侧车向量）上端到端训练；非外购封闭「黑盒 AM3 商品」。"
        ),
        "accuracy_note_zh": (
            "若准确率低：① Strong 模式需命中 BLIP 缓存且 video_id 一致；未命中时已对「正常」类 logit 做小幅补偿（可配 AUDIT_BLIP_MISS_SAFE_LOGIT_BONUS）。"
            "② 推理使用 softmax 温度缩放（AUDIT_SOFTMAX_TEMPERATURE，默认>1 压低过自信）。"
            "③ 文本侧 NLI 仅在 AM3 三模态融合之后加权，随字数与矛盾度自适应；规则库亦为后验，不单独替代音视频与画面。"
            "④ 在线抽特征须与训练共用的 preprocess_encoders.pt；⑤ 五类头能力仍取决于数据与训练，需迭代模型。"
            "⑥ 可选 DeepSeek（AUDIT_DEEPSEEK_ENABLED + DEEPSEEK_API_KEY）：仅向规则层追加关键词线索，超时或失败自动回退。"
        ),
    }


def _rules_path() -> Path:
    return Path(current_app.config.get("AUDIT_RULES_PATH", Path(__file__).resolve().parents[1] / "audit_rules.yaml"))


def _resolve_kind(kind_s: str | None) -> str:
    k = (kind_s or current_app.config.get("AUDIT_MODEL_KIND", "lite")).strip().lower()
    if k not in ("lite", "strong"):
        raise ValueError(f"unsupported model_kind: {k}")
    return k


def _model_ckpt_for_kind(kind: str) -> Path:
    if kind == "strong":
        p = (current_app.config.get("AUDIT_MODEL_PATH_STRONG") or "").strip()
        if p:
            return Path(p)
    elif kind == "lite":
        p = (current_app.config.get("AUDIT_MODEL_PATH_LITE") or "").strip()
        if p:
            return Path(p)
    return Path(current_app.config.get("AUDIT_MODEL_PATH", ""))


def _get_model(kind_s: str | None = None):
    global _device
    kind = _resolve_kind(kind_s)
    ckpt = _model_ckpt_for_kind(kind)
    n_classes = int(current_app.config.get("AUDIT_N_CLASSES", 5))
    device_s = current_app.config.get("AUDIT_DEVICE", "cpu")
    _device = torch.device(device_s)
    key = f"{kind}|{str(ckpt)}|{n_classes}|{device_s}"
    if key not in _MODEL_CACHE:
        if not ckpt.is_file():
            raise FileNotFoundError(f"模型文件不存在: {ckpt}")
        _MODEL_CACHE[key] = load_model(kind, ckpt, n_classes=n_classes, device=_device)
    return _MODEL_CACHE[key], kind


def _predict_safe(
    model: torch.nn.Module,
    feat: Path,
    kind: str,
    blip_dir: Path | None,
    video_id: str | None,
):
    cal = {
        "softmax_temperature": float(current_app.config.get("AUDIT_SOFTMAX_TEMPERATURE", 1.12)),
        "blip_miss_safe_logit_bonus": float(current_app.config.get("AUDIT_BLIP_MISS_SAFE_LOGIT_BONUS", 0.38)),
    }
    with INFERENCE_LOCK:
        return predict_features(
            model,
            feat,
            _device,
            kind,
            blip_cache_dir=blip_dir,
            video_id=video_id,
            calibration=cal,
        )


def _peek_rules_text(fusion_meta: dict) -> str:
    if not isinstance(fusion_meta, dict):
        return ""
    return str(fusion_meta.get("_apply_rules_text") or "").strip()


def _apply_text_aux_blend(probs: list[float], fusion_meta: dict) -> tuple[list[float], dict]:
    """在仍有 _apply_rules_text 时，用多语言 NLI 与 AM3 概率融合（需 AUDIT_TEXT_AUX_ENABLED）。"""
    if not bool(current_app.config.get("AUDIT_TEXT_AUX_ENABLED", True)):
        return list(probs), {"used": False, "disabled": True}
    w = float(current_app.config.get("AUDIT_TEXT_AUX_WEIGHT", 0.32))
    txt = _peek_rules_text(fusion_meta)
    from services.text_zeroshot_aux import blend_am3_with_text_aux

    return blend_am3_with_text_aux(
        probs,
        txt,
        w,
        str(current_app.config.get("AUDIT_DEVICE", "cpu")),
    )


def _annotate_multimodal_post_blend(fusion_meta: dict | None, blend_info: dict) -> None:
    """ NLI 仅为后验，三模态 AM3 已在前一步完成。"""
    if not isinstance(fusion_meta, dict):
        return
    mm = fusion_meta.get("multimodal")
    if isinstance(mm, dict):
        mm["nl_refinement_applied"] = bool(blend_info.get("used"))


def _auxiliary_text_for_rules(fusion_meta: dict) -> str:
    """取出侧车全文供规则层使用，并从 fusion_meta 中删除，避免 API 返回完整 ASR/OCR。"""
    if not isinstance(fusion_meta, dict):
        return ""
    return str(fusion_meta.pop("_apply_rules_text", "") or "")


def _blip_cache_dir_for_inference() -> Path | None:
    """
    BLIP 侧车向量目录：优先 AUDIT_BLIP_CACHE_DIR；未配置且存在 data/blip_cache 则自动使用
    （与 preprocessing/cache_blip_manifest.py 默认输出一致）。
    """
    root = _detection_root()
    s = (current_app.config.get("AUDIT_BLIP_CACHE_DIR") or "").strip()
    if s:
        p = Path(s)
        p = p.resolve() if p.is_absolute() else (root / p).resolve()
        return p if p.is_dir() else None
    cand = root / "data" / "blip_cache"
    return cand if cand.is_dir() else None


def _safe_feature_pt(rel_or_abs: str) -> Path | None:
    root = _detection_root()
    raw = (rel_or_abs or "").strip().replace("\\", "/")
    if not raw:
        return None
    p = Path(raw)
    if not p.is_absolute():
        p = (root / p).resolve()
    else:
        p = p.resolve()
    try:
        p.relative_to(root)
    except ValueError:
        return None
    if p.suffix.lower() != ".pt" or not p.is_file():
        return None
    return p


_VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv"}


def _video_path_allowed_for_encode(root: Path, rel: str) -> Path | None:
    """仅允许项目根下 uploads/ 内的视频，防止任意路径读文件。"""
    raw = (rel or "").strip().replace("\\", "/")
    if not raw or ".." in raw:
        return None
    p = (root / raw).resolve()
    try:
        rp = p.relative_to(root)
    except ValueError:
        return None
    parts = rp.parts
    if len(parts) < 2 or parts[0].lower() != "uploads":
        return None
    if not p.is_file() or p.suffix.lower() not in _VIDEO_EXTS:
        return None
    return p


def _path_under_uploads(root: Path, saved_rel: str) -> Path | None:
    """解析 saved_rel_path，必须落在项目根 uploads/ 下（可不存在，用于删除已丢文件）。"""
    raw = (saved_rel or "").strip().replace("\\", "/")
    if not raw or ".." in raw:
        return None
    p = (root / raw).resolve()
    try:
        rp = p.relative_to(root)
    except ValueError:
        return None
    parts = rp.parts
    if len(parts) < 1 or parts[0].lower() != "uploads":
        return None
    return p


def _delete_upload_disk(root: Path, saved_rel: str, encode_out: Path) -> dict:
    """删除上传视频文件、同路径侧车 .txt、在线抽特征目录下对应 .pt。"""
    info: dict = {"video_removed": False, "txt_removed": False, "feature_removed": False, "errors": []}
    p = _path_under_uploads(root, saved_rel)
    if not p:
        info["errors"].append("invalid_path")
        return info
    if p.is_file():
        try:
            p.unlink()
            info["video_removed"] = True
        except OSError as e:
            info["errors"].append(str(e))
    ttxt = p.with_suffix(".txt")
    if ttxt.is_file():
        try:
            ttxt.unlink()
            info["txt_removed"] = True
        except OSError as e:
            info["errors"].append(str(e))
    rel_norm = saved_rel.strip().replace("\\", "/")
    vid = hashlib.md5(rel_norm.encode("utf-8")).hexdigest()[:16]
    feat = (encode_out / "features" / f"{vid}.pt").resolve()
    try:
        feat.relative_to(encode_out.resolve())
    except ValueError:
        pass
    else:
        if feat.is_file():
            try:
                feat.unlink()
                info["feature_removed"] = True
            except OSError as e:
                info["errors"].append(str(e))
    return info


def _safe_video_path(rel_or_abs: str) -> Path | None:
    """支持 `video/...` 或与 manifest 一致的相对 `Adult Content/...`（自动加 video/）。"""
    root = _detection_root()
    raw = (rel_or_abs or "").strip().replace("\\", "/")
    if not raw:
        return None
    candidates: list[Path] = []
    p = Path(raw)
    if p.is_absolute():
        candidates.append(p.resolve())
    else:
        candidates.append((root / raw).resolve())
        if not raw.lower().startswith("video/"):
            candidates.append((root / "video" / raw).resolve())
    seen: set[str] = set()
    for cand in candidates:
        key = str(cand)
        if key in seen:
            continue
        seen.add(key)
        try:
            cand.relative_to(root)
        except ValueError:
            continue
        if cand.suffix.lower() not in _VIDEO_EXTS or not cand.is_file():
            continue
        return cand
    return None


def _global_violation_from_probs(probs: list[float]) -> float:
    if not probs:
        return 0.0
    return float(max(0.0, min(1.0, 1.0 - probs[0])))


def _manifest_paths() -> list[Path]:
    root = _detection_root()
    raw = (current_app.config.get("AUDIT_MANIFEST_PATHS") or "").strip()
    return parse_manifest_path_list(root, raw)


def _lookup_manifest(feat: Path) -> dict | None:
    return lookup_feature_meta(feat, _detection_root(), _manifest_paths())


def _video_path_from_manifest(feat: Path) -> Path | None:
    meta = _lookup_manifest(feat)
    if not meta or not meta.get("rel_path"):
        return None
    return _safe_video_path(str(meta["rel_path"]))


def _maybe_log_audit(
    feat: Path,
    ruled: dict,
    probs: list[float],
    video_rel: str | None,
    video_id: str | None,
) -> None:
    if not current_app.config.get("AUDIT_LOG_ENABLED", True):
        return
    try:
        from models.audit_log import AuditLog

        vr = (video_rel or "").strip()
        vi = (video_id or "").strip()
        log = AuditLog(
            feature_pt=str(feat).replace("\\", "/")[:1024],
            video_rel_path=vr[:1024] if vr else None,
            video_id=vi[:64] if vi else None,
            predicted_id=int(ruled["predicted_id"]),
            predicted_zh=(str(ruled.get("predicted_zh") or "")[:256] or None),
            confidence=float(ruled["confidence"]),
            need_human_review=bool(ruled.get("need_human_review")),
            severity=(str(ruled.get("severity") or "")[:32] or None),
            probs_json=json.dumps(probs, ensure_ascii=False),
        )
        db.session.add(log)
        db.session.commit()
    except Exception:
        db.session.rollback()


@bp.route("/sample", methods=["GET"])
@jwt_required()
def sample_row():
    """返回一条可用于演示的 feature_pt + 视频路径（从去重训练集或 manifest 读首条有效记录）。"""
    root = _detection_root()
    paths = [
        root / "data/processed_asr_dedup/train.jsonl",
        root / "data/processed_asr_dedup/val.jsonl",
        root / "data/processed_asr_ocr_full/manifest_deduped.jsonl",
    ]
    for jp in paths:
        if not jp.is_file():
            continue
        with jp.open("r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                try:
                    o = json.loads(s)
                except json.JSONDecodeError:
                    continue
                if "error" in o:
                    continue
                fp = o.get("feature_pt")
                rel = o.get("rel_path")
                if not isinstance(fp, str) or not isinstance(rel, str) or not fp or not rel:
                    continue
                feat_path = _safe_feature_pt(fp)
                if feat_path is None:
                    continue
                try:
                    rel_fp = str(feat_path.relative_to(root)).replace("\\", "/")
                except ValueError:
                    rel_fp = str(feat_path).replace("\\", "/")
                return jsonify(
                    {
                        "feature_pt": rel_fp,
                        "video_rel_path": rel.replace("\\", "/"),
                        "video_id": o.get("video_id"),
                        "label_hint": o.get("label_name"),
                        "source": str(jp.relative_to(root)).replace("\\", "/") if jp.is_relative_to(root) else str(jp),
                        "tip": "内置示例数据，可直接做「完整检测」演示。",
                    }
                ), 200
    return jsonify({"error": "未找到示例 jsonl（需存在 processed_asr_dedup/train.jsonl 或 manifest_deduped）"}), 404


@bp.route("/lookup", methods=["GET"])
@jwt_required()
def lookup():
    """Query: feature_pt= 相对或绝对路径（位于项目根下）。"""
    raw = request.args.get("feature_pt") or request.args.get("featurePath") or ""
    feat = _safe_feature_pt(str(raw))
    if feat is None:
        return jsonify({"error": "invalid feature_pt"}), 400
    meta = _lookup_manifest(feat)
    if not meta:
        return jsonify({"feature_pt": str(feat).replace("\\", "/"), "manifest_match": None}), 200
    return jsonify({"feature_pt": str(feat).replace("\\", "/"), "manifest_match": meta}), 200


@bp.route("/rules", methods=["GET"])
def get_rules():
    rules = load_rules(_rules_path())
    return jsonify(rules), 200


@bp.route("/predict", methods=["POST"])
@jwt_required()
def predict():
    """
    JSON: { "feature_pt": "data/processed_asr_ocr_full/features/xxx.pt" }
    相对路径相对于 DETECTION_ROOT。
    """
    data = request.get_json(silent=True) or {}
    rel = data.get("feature_pt") or data.get("featurePath")
    video_id = data.get("video_id") or data.get("videoId")
    feat = _safe_feature_pt(str(rel))
    if feat is None:
        return jsonify({"error": "invalid or missing feature_pt (must be under project root)"}), 400
    req_kind = data.get("model_kind") or data.get("mode")
    try:
        model, kind = _get_model(str(req_kind) if req_kind else None)
    except Exception as e:
        return jsonify({"error": str(e), "hint": "设置环境变量 AUDIT_MODEL_PATH(_LITE/_STRONG) / AUDIT_MODEL_KIND"}), 503

    blip_dir = _blip_cache_dir_for_inference()
    try:
        probs, logits, fusion_meta = _predict_safe(
            model,
            feat,
            kind,
            blip_dir,
            str(video_id).strip() if video_id else None,
        )
    except Exception as e:
        return jsonify({"error": f"inference failed: {e}"}), 500

    probs, blend_info = _apply_text_aux_blend(probs, fusion_meta)
    if isinstance(fusion_meta, dict):
        fusion_meta["text_aux_blend"] = blend_info
        _annotate_multimodal_post_blend(fusion_meta, blend_info)
    aux = _auxiliary_text_for_rules(fusion_meta)
    aux2, ds_meta = merge_aux_with_deepseek(
        aux,
        _deepseek_cfg(),
        for_batch=False,
        client_disable=_client_skip_deepseek(data),
    )
    rules = load_rules(_rules_path())
    ruled = apply_rules(
        probs,
        rules,
        auxiliary_text=aux2,
        runtime_overrides=_runtime_rule_overrides_from(data),
    )
    ruled["llm_enrich"] = ds_meta
    fc = _finalize_audit_display(probs, ruled)
    meta = _lookup_manifest(feat)
    body = {
        "feature_pt": str(feat).replace("\\", "/"),
        "probs": probs,
        "logits": logits,
        "rule_result": ruled,
        "manifest_match": meta,
        "fusion_meta": fusion_meta,
        "friendly_categories": fc,
        "preprocess_fact_sheet": _preprocess_fact_sheet(),
        "model_kind_used": kind,
    }
    if meta:
        body["video_rel_path"] = meta.get("rel_path")
        if not video_id and meta.get("video_id"):
            body["video_id"] = meta.get("video_id")
    vid_out = body.get("video_id")
    if not vid_out and video_id:
        vid_out = str(video_id).strip()
    _maybe_log_audit(feat, ruled, probs, body.get("video_rel_path"), vid_out if isinstance(vid_out, str) else None)
    return jsonify(body), 200


@bp.route("/timeline", methods=["POST"])
@jwt_required()
def timeline():
    """
    JSON:
      video_rel_path: 相对项目根的视频路径（必填）
      feature_pt: 可选，用于从模型取 1-p(safe) 作为全局违规先验
      global_violation_prob: 可选，0~1，不填且未给 feature_pt 时用默认 0.35
      blend_global, max_frames, fps_sample, peak_threshold: 可选
    """
    data = request.get_json(silent=True) or {}
    vp = _safe_video_path(str(data.get("video_rel_path") or data.get("video_path") or ""))
    feat_for_gv: Path | None = None
    if vp is None:
        rel_feat = data.get("feature_pt") or data.get("featurePath")
        if rel_feat:
            feat_for_gv = _safe_feature_pt(str(rel_feat))
            if feat_for_gv is not None:
                vp = _video_path_from_manifest(feat_for_gv)
    if vp is None:
        return jsonify(
            {
                "error": "invalid or missing video_rel_path (可仅传 feature_pt，将从 manifest 反查 rel_path)",
            }
        ), 400

    gv = data.get("global_violation_prob")
    if gv is None:
        rel_feat = data.get("feature_pt") or data.get("featurePath")
        feat = feat_for_gv if feat_for_gv is not None else (_safe_feature_pt(str(rel_feat)) if rel_feat else None)
        if feat is not None:
            try:
                req_kind = data.get("model_kind") or data.get("mode")
                model, kind = _get_model(str(req_kind) if req_kind else None)
                blip_dir = _blip_cache_dir_for_inference()
                vid = data.get("video_id") or data.get("videoId")
                if not vid:
                    m = _lookup_manifest(feat)
                    if m and m.get("video_id"):
                        vid = m.get("video_id")
                probs, _, _fm = _predict_safe(
                    model,
                    feat,
                    kind,
                    blip_dir,
                    str(vid).strip() if vid else None,
                )
                if isinstance(_fm, dict):
                    probs, _bi = _apply_text_aux_blend(probs, _fm)
                    _annotate_multimodal_post_blend(_fm, _bi)
                gv = _global_violation_from_probs(probs)
            except Exception:
                gv = None
        if gv is None:
            gv = 0.35
    gv = float(gv)

    blend = float(data.get("blend_global", 0.55))
    max_frames = int(data.get("max_frames", 32))
    fps_sample = float(data.get("fps_sample", 1.0))
    peak_th = float(data.get("peak_threshold", 0.62))
    merge_gap = float(data.get("merge_gap_sec", 1.6))
    min_seg = float(data.get("min_segment_sec", 0.8))
    dur = _probe_duration_sec(vp)
    sd = _long_video_soft_degrade(dur)
    if sd:
        fps_sample = min(fps_sample, float(sd["fps_sample_cap"]))
        max_frames = min(max_frames, int(sd["max_frames_cap"]))

    try:
        tl = build_timeline(
            vp,
            global_violation_prob=gv,
            fps_sample=fps_sample,
            max_frames=max_frames,
            blend_global=blend,
            peak_threshold=peak_th,
            merge_gap_sec=merge_gap,
            min_segment_sec=min_seg,
        )
    except Exception as e:
        return jsonify({"error": f"timeline failed: {e}"}), 500

    root = _detection_root()
    try:
        tl["video_rel_path"] = str(vp.relative_to(root)).replace("\\", "/")
    except ValueError:
        tl["video_rel_path"] = str(vp).replace("\\", "/")
    return jsonify(tl), 200


@bp.route("/analyze", methods=["POST"])
@jwt_required()
def analyze():
    """
    一次返回：分类 + 规则 + 时间轴/热力图。
    需 feature_pt；video_rel_path 可省略（从 manifest 反查 rel_path）。
    """
    data = request.get_json(silent=True) or {}
    feat = _safe_feature_pt(str(data.get("feature_pt") or data.get("featurePath") or ""))
    if feat is None:
        return jsonify({"error": "invalid feature_pt"}), 400
    vp = _safe_video_path(str(data.get("video_rel_path") or data.get("video_path") or ""))
    meta = _lookup_manifest(feat)
    if vp is None:
        vp = _video_path_from_manifest(feat)
    if vp is None:
        return jsonify({"error": "invalid video_rel_path 且 manifest 中未找到对应 rel_path"}), 400

    req_kind = data.get("model_kind") or data.get("mode")
    try:
        model, kind = _get_model(str(req_kind) if req_kind else None)
    except Exception as e:
        return jsonify({"error": str(e)}), 503

    blip_dir = _blip_cache_dir_for_inference()
    video_id = data.get("video_id") or data.get("videoId")
    if not video_id and meta and meta.get("video_id"):
        video_id = meta.get("video_id")
    try:
        probs, logits, fusion_meta = _predict_safe(
            model,
            feat,
            kind,
            blip_dir,
            str(video_id).strip() if video_id else None,
        )
    except Exception as e:
        return jsonify({"error": f"inference failed: {e}"}), 500

    probs, blend_info = _apply_text_aux_blend(probs, fusion_meta)
    if isinstance(fusion_meta, dict):
        fusion_meta["text_aux_blend"] = blend_info
        _annotate_multimodal_post_blend(fusion_meta, blend_info)
    aux = _auxiliary_text_for_rules(fusion_meta)
    aux2, ds_meta = merge_aux_with_deepseek(
        aux,
        _deepseek_cfg(),
        for_batch=False,
        client_disable=_client_skip_deepseek(data),
    )
    rules = load_rules(_rules_path())
    ruled = apply_rules(
        probs,
        rules,
        auxiliary_text=aux2,
        runtime_overrides=_runtime_rule_overrides_from(data),
    )
    ruled["llm_enrich"] = ds_meta
    fc = _finalize_audit_display(probs, ruled)
    gv = _global_violation_from_probs(probs)

    blend = float(data.get("blend_global", 0.55))
    max_frames = int(data.get("max_frames", 32))
    fps_sample = float(data.get("fps_sample", 1.0))
    peak_th = float(data.get("peak_threshold", 0.62))
    merge_gap = float(data.get("merge_gap_sec", 1.6))
    min_seg = float(data.get("min_segment_sec", 0.8))
    try:
        tl = build_timeline(
            vp,
            global_violation_prob=gv,
            fps_sample=fps_sample,
            max_frames=max_frames,
            blend_global=blend,
            peak_threshold=peak_th,
            merge_gap_sec=merge_gap,
            min_segment_sec=min_seg,
        )
    except Exception as e:
        return jsonify({"error": f"timeline failed: {e}"}), 500

    root = _detection_root()
    try:
        vrel = str(vp.relative_to(root)).replace("\\", "/")
    except ValueError:
        vrel = str(vp).replace("\\", "/")
    out = {
        "feature_pt": str(feat).replace("\\", "/"),
        "video_rel_path": vrel,
        "probs": probs,
        "logits": logits,
        "rule_result": ruled,
        "timeline": tl,
        "manifest_match": meta,
        "fusion_meta": fusion_meta,
        "friendly_categories": fc,
        "preprocess_fact_sheet": _preprocess_fact_sheet(),
        "model_kind_used": kind,
        "timeline_params_used": {
            "fps_sample": fps_sample,
            "max_frames": max_frames,
            "blend_global": blend,
            "peak_threshold": peak_th,
            "merge_gap_sec": merge_gap,
            "min_segment_sec": min_seg,
            "video_duration_sec": round(float(dur), 2) if dur is not None else None,
            "soft_degrade": sd,
        },
    }
    if meta and meta.get("video_id"):
        out["video_id"] = meta.get("video_id")
    vid_log = out.get("video_id")
    if not vid_log and video_id:
        vid_log = str(video_id).strip()
    if vid_log is not None and not isinstance(vid_log, str):
        vid_log = str(vid_log)
    _maybe_log_audit(feat, ruled, probs, vrel, vid_log)
    return jsonify(out), 200


@bp.route("/batch", methods=["POST"])
@jwt_required()
def batch_predict():
    """
    JSON: { "items": [ { "feature_pt", "video_id"? }, ... ] } 或 { "feature_pts": ["path1", ...] }
    不写审核日志（避免刷屏）；需要落库请逐条调用 /predict。
    """
    data = request.get_json(silent=True) or {}
    raw_items = data.get("items")
    if raw_items is None and data.get("feature_pts") is not None:
        fp_list = data["feature_pts"]
        if not isinstance(fp_list, list):
            return jsonify({"error": "feature_pts must be a list"}), 400
        raw_items = [{"feature_pt": x} for x in fp_list]
    if not isinstance(raw_items, list) or not raw_items:
        return jsonify({"error": 'need non-empty "items" or "feature_pts"'}), 400

    max_n = int(current_app.config.get("AUDIT_BATCH_MAX", 48))
    if len(raw_items) > max_n:
        return jsonify({"error": f"at most {max_n} items"}), 400

    req_kind = data.get("model_kind") or data.get("mode")
    try:
        model, kind = _get_model(str(req_kind) if req_kind else None)
    except Exception as e:
        return jsonify({"error": str(e)}), 503

    blip_dir = _blip_cache_dir_for_inference()
    rules = load_rules(_rules_path())
    results: list[dict] = []

    for it in raw_items:
        if not isinstance(it, dict):
            results.append({"ok": False, "error": "item must be object"})
            continue
        fp = it.get("feature_pt") or it.get("featurePath")
        feat = _safe_feature_pt(str(fp or ""))
        if feat is None:
            results.append({"ok": False, "feature_pt": fp, "error": "invalid feature_pt"})
            continue
        vid = it.get("video_id") or it.get("videoId")
        try:
            probs, logits, fusion_meta = _predict_safe(
                model,
                feat,
                kind,
                blip_dir,
                str(vid).strip() if vid else None,
            )
            probs, blend_info = _apply_text_aux_blend(probs, fusion_meta)
            if isinstance(fusion_meta, dict):
                fusion_meta["text_aux_blend"] = blend_info
                _annotate_multimodal_post_blend(fusion_meta, blend_info)
            aux = _auxiliary_text_for_rules(fusion_meta)
            aux2, ds_meta = merge_aux_with_deepseek(
                aux,
                _deepseek_cfg(),
                for_batch=True,
                client_disable=_client_skip_deepseek(it if isinstance(it, dict) else {}),
            )
            ruled = apply_rules(
                probs,
                rules,
                auxiliary_text=aux2,
                runtime_overrides=_runtime_rule_overrides_from(it),
            )
            ruled["llm_enrich"] = ds_meta
            fc = _finalize_audit_display(probs, ruled)
            m = _lookup_manifest(feat)
            row: dict = {
                "ok": True,
                "feature_pt": str(feat).replace("\\", "/"),
                "probs": probs,
                "logits": logits,
                "rule_result": ruled,
                "manifest_match": m,
                "fusion_meta": fusion_meta,
                "friendly_categories": fc,
            }
            if m:
                row["video_rel_path"] = m.get("rel_path")
            results.append(row)
        except Exception as e:
            results.append({"ok": False, "feature_pt": str(feat).replace("\\", "/"), "error": str(e)})

    return jsonify({"count": len(results), "results": results}), 200


@bp.route("/history", methods=["GET"])
@jwt_required()
def history():
    """最近审核记录（SQLite）。"""
    if not current_app.config.get("AUDIT_LOG_ENABLED", True):
        return jsonify({"enabled": False, "items": [], "total": 0}), 200

    from models.audit_log import AuditLog

    try:
        limit = min(max(int(request.args.get("limit", 40)), 1), 200)
        offset = max(int(request.args.get("offset", 0)), 0)
        total = AuditLog.query.count()
        rows = AuditLog.query.order_by(AuditLog.id.desc()).offset(offset).limit(limit).all()
        return jsonify(
            {
                "enabled": True,
                "total": total,
                "offset": offset,
                "limit": limit,
                "items": [r.to_dict() for r in rows],
            }
        ), 200
    except Exception as e:
        return jsonify({"error": str(e), "enabled": True, "items": []}), 500


@bp.route("/review-candidates", methods=["GET"])
@jwt_required()
def review_candidates():
    """导出人工复核候选（来自 audit_logs），供标注回写。"""
    if not current_app.config.get("AUDIT_LOG_ENABLED", True):
        return jsonify({"enabled": False, "items": [], "total": 0}), 200
    from models.audit_log import AuditLog

    try:
        limit = min(max(int(request.args.get("limit", 200)), 1), 5000)
        max_conf = float(request.args.get("max_confidence", 0.62))
        only_need = str(request.args.get("need_review_only", "1")).strip().lower() in ("1", "true", "yes")
        q = AuditLog.query
        if only_need:
            q = q.filter(AuditLog.need_human_review.is_(True))
        q = q.order_by(AuditLog.id.desc())
        rows = q.limit(limit * 3).all()
        items: list[dict] = []
        seen: set[str] = set()
        for r in rows:
            conf = float(r.confidence or 0.0)
            if not r.need_human_review and conf > max_conf:
                continue
            key = (r.video_rel_path or "").strip() or (r.feature_pt or "").strip()
            if not key or key in seen:
                continue
            seen.add(key)
            items.append(
                {
                    "video_rel_path": r.video_rel_path,
                    "feature_pt": r.feature_pt,
                    "video_id": r.video_id,
                    "suggested_label_id": int(r.predicted_id),
                    "suggested_label_name": r.predicted_zh,
                    "confidence": conf,
                    "need_human_review": bool(r.need_human_review),
                    "severity": r.severity,
                    "audit_log_id": int(r.id),
                    "notes": "",
                }
            )
            if len(items) >= limit:
                break
        return jsonify({"enabled": True, "total": len(items), "items": items}), 200
    except Exception as e:
        return jsonify({"error": str(e), "enabled": True, "items": []}), 500


@bp.route("/review-validate", methods=["POST"])
@jwt_required()
def review_validate():
    """
    校验复核 CSV 模板：
    必需列：video_rel_path, final_label_id
    可选列：final_label_name, notes
    """
    up = request.files.get("file")
    if up is None or not up.filename:
        return jsonify({"error": "missing file"}), 400
    try:
        raw = up.read()
        text = raw.decode("utf-8-sig", errors="replace")
    except Exception as e:  # noqa: BLE001
        return jsonify({"error": f"read file failed: {e}"}), 400
    sio = StringIO(text)
    try:
        rd = csv.DictReader(sio)
    except Exception as e:  # noqa: BLE001
        return jsonify({"error": f"csv parse failed: {e}"}), 400
    headers = [str(x).strip() for x in (rd.fieldnames or []) if x is not None]
    req_cols = {"video_rel_path", "final_label_id"}
    miss = [c for c in req_cols if c not in headers]
    if miss:
        return jsonify({"ok": False, "error": f"missing required columns: {', '.join(miss)}", "headers": headers}), 200

    total = 0
    ok_rows = 0
    bad_rows = 0
    items: list[dict] = []
    seen_path: set[str] = set()
    dup_count = 0
    for idx, row in enumerate(rd, start=2):
        total += 1
        rel = str((row or {}).get("video_rel_path") or "").strip().replace("\\", "/")
        lid_s = str((row or {}).get("final_label_id") or "").strip()
        note = str((row or {}).get("notes") or "").strip()
        err = ""
        if not rel:
            err = "video_rel_path empty"
        else:
            if rel in seen_path:
                dup_count += 1
            seen_path.add(rel)
        lid = None
        if not err:
            try:
                lid = int(float(lid_s))
            except (TypeError, ValueError):
                err = "final_label_id invalid"
        if not err and (lid is None or lid < 0 or lid > 4):
            err = "final_label_id out of range [0,4]"
        if err:
            bad_rows += 1
            if len(items) < 120:
                items.append({"line": idx, "ok": False, "video_rel_path": rel, "error": err, "notes": note})
        else:
            ok_rows += 1
            if len(items) < 120:
                items.append({"line": idx, "ok": True, "video_rel_path": rel, "final_label_id": lid, "notes": note})
    return (
        jsonify(
            {
                "ok": bad_rows == 0,
                "headers": headers,
                "summary": {
                    "total_rows": total,
                    "ok_rows": ok_rows,
                    "bad_rows": bad_rows,
                    "duplicate_paths": dup_count,
                },
                "preview": items,
            }
        ),
        200,
    )


@bp.route("/upload", methods=["POST"])
@jwt_required()
def upload_video():
    """multipart file 字段名 file；保存到 uploads/incoming/。需登录。"""
    uid = int(get_jwt_identity())
    if "file" not in request.files:
        return jsonify({"error": 'use form field name "file"'}), 400
    f = request.files["file"]
    if not f or not f.filename:
        return jsonify({"error": "empty filename"}), 400

    ext = Path(f.filename).suffix.lower()
    if ext not in _VIDEO_EXTS:
        return jsonify({"error": f"allowed extensions: {sorted(_VIDEO_EXTS)}"}), 400

    root = _detection_root()
    max_b = int(current_app.config.get("AUDIT_UPLOAD_MAX_BYTES", 500 * 1024 * 1024))
    rec_sec, hard_sec = _upload_time_limits()

    stem = secure_filename(Path(f.filename).stem)[:80] or "video"
    name = f"{uuid.uuid4().hex[:12]}_{stem}{ext}"
    incoming = root / "uploads" / "incoming"
    incoming.mkdir(parents=True, exist_ok=True)
    dest = incoming / name
    try:
        f.save(str(dest))
    except Exception as e:
        return jsonify({"error": f"save failed: {e}"}), 500

    sz = dest.stat().st_size
    if sz > max_b:
        try:
            dest.unlink()
        except OSError:
            pass
        return jsonify({"error": f"文件过大（上限 {max_b} 字节）"}), 400

    dur = _probe_duration_sec(dest)
    if dur is not None and dur > float(hard_sec):
        try:
            dest.unlink()
        except OSError:
            pass
        return jsonify({"error": f"视频时长超限（上限 {hard_sec} 秒），请分段上传。", "duration_sec": round(dur, 2)}), 400

    h = hashlib.md5()
    with open(dest, "rb") as fp:
        for block in iter(lambda: fp.read(1 << 20), b""):
            h.update(block)
    rel = str(dest.relative_to(root)).replace("\\", "/")
    vu = VideoUpload(
        user_id=uid,
        saved_rel_path=rel,
        original_filename=f.filename[:512],
        size_bytes=sz,
        md5_hex=h.hexdigest(),
        method="simple",
    )
    db.session.add(vu)
    db.session.commit()
    blip = _enqueue_blip_cache(rel)
    warning = None
    if dur is not None and dur > float(rec_sec):
        warning = (
            f"当前视频时长 {dur:.1f} 秒，建议控制在 {rec_sec} 秒以内；系统将对长视频自动降采样以提升处理速度。"
        )
    return jsonify(
        {
            "saved_rel_path": rel,
            "video_id": _video_id_from_rel(rel),
            "md5_hex": vu.md5_hex,
            "blip": blip,
            "duration_sec": round(float(dur), 2) if dur is not None else None,
            "warning": warning,
            "hint": "可点击「提取特征并检测」生成 .pt 后分析；已异步触发 BLIP 侧车缓存生成。",
        }
    ), 200


@bp.route("/upload/init", methods=["POST"])
@jwt_required()
def upload_init():
    """初始化分片会话，返回 upload_id / chunk_size / total_chunks。"""
    uid = int(get_jwt_identity())
    data = request.get_json(silent=True) or {}
    raw_name = data.get("filename") or "video.mp4"
    filename = secure_filename(Path(str(raw_name)).name)[:200] or "video.mp4"
    try:
        total_size = int(data.get("total_size", 0))
    except (TypeError, ValueError):
        return jsonify({"error": "invalid total_size"}), 400
    max_b = int(current_app.config.get("AUDIT_UPLOAD_MAX_BYTES", 500 * 1024 * 1024))
    rec_sec, hard_sec = _upload_time_limits()
    if total_size <= 0 or total_size > max_b:
        return jsonify({"error": f"invalid total_size（1～{max_b}）"}), 400
    try:
        duration_hint_sec = float(data.get("duration_sec", 0) or 0)
    except (TypeError, ValueError):
        duration_hint_sec = 0.0
    if duration_hint_sec > float(hard_sec):
        return jsonify({"error": f"视频时长超限（上限 {hard_sec} 秒），请分段上传。", "duration_sec": round(duration_hint_sec, 2)}), 400
    try:
        req_chunk = int(data.get("chunk_size", 2 * 1024 * 1024))
    except (TypeError, ValueError):
        req_chunk = 2 * 1024 * 1024
    chunk_size = max(256 * 1024, min(req_chunk, 8 * 1024 * 1024))
    total_chunks = (total_size + chunk_size - 1) // chunk_size
    upload_id = str(uuid.uuid4())
    sess = UploadSession(
        upload_id=upload_id,
        user_id=uid,
        original_filename=filename,
        total_size=total_size,
        chunk_size=chunk_size,
        total_chunks=total_chunks,
        received_json=json.dumps([False] * total_chunks),
        status="pending",
    )
    db.session.add(sess)
    db.session.commit()
    root = _detection_root()
    (root / "uploads" / "chunk_temp" / upload_id).mkdir(parents=True, exist_ok=True)
    return jsonify(
        {
            "upload_id": upload_id,
            "chunk_size": chunk_size,
            "total_chunks": total_chunks,
            "max_bytes": max_b,
            "upload_recommended_max_sec": rec_sec,
            "upload_hard_max_sec": hard_sec,
        }
    ), 200


@bp.route("/upload/chunk", methods=["POST"])
@jwt_required()
def upload_chunk():
    """表单字段：upload_id, chunk_index；文件字段 file。"""
    uid = int(get_jwt_identity())
    upload_id = (request.form.get("upload_id") or "").strip()
    try:
        chunk_index = int(request.form.get("chunk_index", ""))
    except (TypeError, ValueError):
        return jsonify({"error": "invalid chunk_index"}), 400
    if "file" not in request.files:
        return jsonify({"error": 'missing file field "file"'}), 400
    sess = db.session.get(UploadSession, upload_id)
    if not sess or sess.user_id != uid:
        return jsonify({"error": "invalid upload_id"}), 404
    if sess.status != "pending":
        return jsonify({"error": "session not pending"}), 400
    if chunk_index < 0 or chunk_index >= sess.total_chunks:
        return jsonify({"error": "chunk_index out of range"}), 400
    lst = sess.received_list()
    if lst[chunk_index]:
        return jsonify({"ok": True, "dedup": True, "received": sum(lst), "total_chunks": sess.total_chunks}), 200

    is_last = chunk_index == sess.total_chunks - 1
    expected = sess.total_size - sess.chunk_size * (sess.total_chunks - 1) if is_last else sess.chunk_size

    root = _detection_root()
    part_dir = root / "uploads" / "chunk_temp" / upload_id
    part_dir.mkdir(parents=True, exist_ok=True)
    part_path = part_dir / f"part_{chunk_index:06d}"
    up = request.files["file"]
    up.save(str(part_path))
    actual = part_path.stat().st_size
    if actual != expected:
        try:
            part_path.unlink()
        except OSError:
            pass
        return jsonify({"error": f"分片大小不符：期望 {expected}，实际 {actual}"}), 400

    lst[chunk_index] = True
    sess.set_received(lst)
    db.session.commit()
    return jsonify({"ok": True, "received": sum(lst), "total_chunks": sess.total_chunks}), 200


@bp.route("/upload/complete", methods=["POST"])
@jwt_required()
def upload_complete():
    """JSON：upload_id, md5_hex（整文件 MD5，32 位小写十六进制）。"""
    uid = int(get_jwt_identity())
    data = request.get_json(silent=True) or {}
    upload_id = (data.get("upload_id") or "").strip()
    md5_hex = (data.get("md5_hex") or data.get("file_md5") or "").strip().lower()
    if not md5_hex or len(md5_hex) != 32:
        return jsonify({"error": "请提供整文件 md5_hex（32 位）"}), 400
    sess = db.session.get(UploadSession, upload_id)
    if not sess or sess.user_id != uid:
        return jsonify({"error": "invalid upload_id"}), 404
    if sess.status != "pending":
        return jsonify({"error": "session not pending"}), 400
    lst = sess.received_list()
    if not all(lst):
        missing = [i for i, v in enumerate(lst) if not v]
        return jsonify({"error": "分片未收齐", "missing_indices": missing[:50]}), 400

    root = _detection_root()
    rec_sec, hard_sec = _upload_time_limits()
    td = root / "uploads" / "chunk_temp" / upload_id
    dest_parts = sorted(td.glob("part_*"))
    if len(dest_parts) != sess.total_chunks:
        return jsonify({"error": "分片文件缺失"}), 500

    ext = Path(sess.original_filename).suffix.lower()
    if ext not in _VIDEO_EXTS:
        ext = ".mp4"
    stem = secure_filename(Path(sess.original_filename).stem)[:80] or "video"
    incoming = root / "uploads" / "incoming"
    incoming.mkdir(parents=True, exist_ok=True)
    final_name = f"{uuid.uuid4().hex[:12]}_{stem}{ext}"
    final_path = incoming / final_name

    h = hashlib.md5()
    total = 0
    try:
        with open(final_path, "wb") as merged:
            for p in dest_parts:
                with open(p, "rb") as fp:
                    while True:
                        block = fp.read(1 << 20)
                        if not block:
                            break
                        merged.write(block)
                        h.update(block)
                        total += len(block)
        if total != sess.total_size:
            try:
                final_path.unlink()
            except OSError:
                pass
            return jsonify({"error": "合并后大小与声明不一致"}), 400
        digest = h.hexdigest()
        if digest != md5_hex:
            try:
                final_path.unlink()
            except OSError:
                pass
            return jsonify({"error": "MD5 不一致", "server_md5": digest}), 400

        dur = _probe_duration_sec(final_path)
        if dur is not None and dur > float(hard_sec):
            try:
                final_path.unlink()
            except OSError:
                pass
            return jsonify({"error": f"视频时长超限（上限 {hard_sec} 秒），请分段上传。", "duration_sec": round(dur, 2)}), 400

        rel = str(final_path.relative_to(root)).replace("\\", "/")
        vu = VideoUpload(
            user_id=uid,
            saved_rel_path=rel,
            original_filename=sess.original_filename[:512],
            size_bytes=total,
            md5_hex=digest,
            method="chunked",
        )
        db.session.add(vu)
        db.session.delete(sess)
        db.session.commit()

        for p in dest_parts:
            try:
                p.unlink()
            except OSError:
                pass
        try:
            td.rmdir()
        except OSError:
            pass
    except Exception as e:
        db.session.rollback()
        try:
            if final_path.exists():
                final_path.unlink()
        except OSError:
            pass
        return jsonify({"error": f"merge failed: {e}"}), 500

    blip = _enqueue_blip_cache(rel)
    warning = None
    dur2 = _probe_duration_sec(final_path)
    if dur2 is not None and dur2 > float(rec_sec):
        warning = (
            f"当前视频时长 {dur2:.1f} 秒，建议控制在 {rec_sec} 秒以内；系统将对长视频自动降采样以提升处理速度。"
        )
    return jsonify(
        {
            "saved_rel_path": rel,
            "video_id": _video_id_from_rel(rel),
            "md5_hex": digest,
            "blip": blip,
            "duration_sec": round(float(dur2), 2) if dur2 is not None else None,
            "warning": warning,
            "hint": "分片上传完成，可「提取特征并检测」。已异步触发 BLIP 侧车缓存生成。",
        }
    ), 200


@bp.route("/my-uploads", methods=["GET"])
@jwt_required()
def my_uploads():
    """当前用户上传历史；管理员可加 ?all=1 查看全部。"""
    uid = int(get_jwt_identity())
    claims = get_jwt()
    role = claims.get("role", "user")
    q = VideoUpload.query
    if role != "admin" or request.args.get("all") != "1":
        q = q.filter_by(user_id=uid)
    q = q.order_by(VideoUpload.id.desc())
    limit = min(max(int(request.args.get("limit", 40)), 1), 200)
    rows = q.limit(limit).all()
    return jsonify({"items": [r.to_dict() for r in rows], "limit": limit}), 200


@bp.route("/uploads/<int:upload_id>", methods=["DELETE"])
@jwt_required()
def delete_upload_record(upload_id: int):
    """
    删除一条上传记录及磁盘视频（uploads/ 下）。
    普通用户仅能删自己的记录；管理员可删任意用户的记录。
    """
    uid = int(get_jwt_identity())
    claims = get_jwt()
    role = claims.get("role", "user")
    vu = db.session.get(VideoUpload, upload_id)
    if not vu:
        return jsonify({"error": "记录不存在"}), 404
    if role != "admin" and vu.user_id != uid:
        return jsonify({"error": "无权删除该记录"}), 403
    root = _detection_root()
    enc_out = Path(str(current_app.config.get("AUDIT_ENCODE_OUTPUT_DIR", root / "data/audit_upload_features")))
    enc_out = enc_out.resolve()
    disk_info = _delete_upload_disk(root, vu.saved_rel_path, enc_out)
    db.session.delete(vu)
    db.session.commit()
    return jsonify({"ok": True, "disk": disk_info}), 200


@bp.route("/stats", methods=["GET"])
@jwt_required()
def audit_stats():
    """仪表盘：我的上传数、系统审核记录数；管理员额外可见用户数与全站上传数。"""
    uid = int(get_jwt_identity())
    claims = get_jwt()
    role = claims.get("role", "user")
    from models.audit_log import AuditLog
    from models.user import User
    from models.video_upload import VideoUpload

    my_uploads = VideoUpload.query.filter_by(user_id=uid).count()
    total_audits = AuditLog.query.count()
    body: dict = {
        "my_uploads": my_uploads,
        "total_audit_logs": total_audits,
    }
    if role == "admin":
        body["users_count"] = User.query.count()
        body["uploads_total"] = VideoUpload.query.count()
    return jsonify(body), 200


@bp.route("/status", methods=["GET"])
def audit_status():
    """模型路径、BLIP 缓存目录、抽特征开关等（便于答辩前自检）。"""
    root = _detection_root()
    kind = _resolve_kind(current_app.config.get("AUDIT_MODEL_KIND", "lite"))
    ckpt = _model_ckpt_for_kind(kind)
    ckpt_lite = _model_ckpt_for_kind("lite")
    ckpt_strong = _model_ckpt_for_kind("strong")
    blip_dir = _blip_cache_dir_for_inference()
    enc_out = Path(str(current_app.config.get("AUDIT_ENCODE_OUTPUT_DIR", "")))
    label_y = Path(str(current_app.config.get("AUDIT_LABEL_YAML", "")))
    rec_sec, hard_sec = _upload_time_limits()
    soft_degrade_on = bool(current_app.config.get("AUDIT_LONG_VIDEO_SOFT_DEGRADE_ENABLED", True))
    return jsonify(
        {
            "detection_root": str(root).replace("\\", "/"),
            "model_kind": kind,
            "model_path": str(ckpt).replace("\\", "/"),
            "model_exists": ckpt.is_file(),
            "model_path_lite": str(ckpt_lite).replace("\\", "/"),
            "model_path_lite_exists": ckpt_lite.is_file(),
            "model_path_strong": str(ckpt_strong).replace("\\", "/"),
            "model_path_strong_exists": ckpt_strong.is_file(),
            "n_classes": int(current_app.config.get("AUDIT_N_CLASSES", 5)),
            "device": current_app.config.get("AUDIT_DEVICE", "cpu"),
            "blip_cache_dir": str(blip_dir).replace("\\", "/") if blip_dir else None,
            "encode_enabled": bool(current_app.config.get("AUDIT_ENCODE_ENABLED", True)),
            "encode_device": current_app.config.get("AUDIT_ENCODE_DEVICE", "cpu"),
            "encode_output_dir": str(enc_out).replace("\\", "/"),
            "label_yaml_exists": label_y.is_file(),
            "open_register": bool(current_app.config.get("AUDIT_OPEN_REGISTER", True)),
            "upload_max_bytes": int(current_app.config.get("AUDIT_UPLOAD_MAX_BYTES", 500 * 1024 * 1024)),
            "upload_recommended_max_sec": rec_sec,
            "upload_hard_max_sec": hard_sec,
            "long_video_soft_degrade_enabled": soft_degrade_on,
            "long_video_fps_sample_cap": float(current_app.config.get("AUDIT_LONG_VIDEO_FPS_SAMPLE", 0.55)),
            "long_video_max_frames_cap": int(current_app.config.get("AUDIT_LONG_VIDEO_MAX_FRAMES", 24)),
            "long_video_min_frames_cap": int(current_app.config.get("AUDIT_LONG_VIDEO_MIN_FRAMES", 10)),
        }
    ), 200


@bp.route("/blip-status", methods=["GET"])
@jwt_required()
def blip_status():
    """
    查询单视频 BLIP 侧车状态。
    参数二选一：
      - video_id
      - saved_rel_path（自动换算 video_id）
    """
    root = _detection_root()
    video_id = (request.args.get("video_id") or "").strip()
    rel = (request.args.get("saved_rel_path") or "").strip()
    if not video_id and rel:
        video_id = _video_id_from_rel(rel)
    if not video_id:
        return jsonify({"error": "need video_id or saved_rel_path"}), 400
    cdir = _blip_cache_dir_for_write(root)
    cpath = (cdir / f"{video_id}.pt").resolve()
    if cpath.is_file():
        return jsonify(
            {
                "video_id": video_id,
                "status": "ready",
                "cache_path": str(cpath).replace("\\", "/"),
            }
        ), 200
    with BLIP_TASK_LOCK:
        st = dict(BLIP_TASKS.get(video_id) or {})
    if st.get("status") == "pending":
        return jsonify(
            {
                "video_id": video_id,
                "status": "pending",
                "cache_path": st.get("cache_path"),
            }
        ), 200
    if st.get("status") == "failed":
        return jsonify(
            {
                "video_id": video_id,
                "status": "failed",
                "cache_path": st.get("cache_path"),
                "error": st.get("error"),
            }
        ), 200
    return jsonify({"video_id": video_id, "status": "missing", "cache_path": str(cpath).replace("\\", "/")}), 200


@bp.route("/runtime-metrics", methods=["GET"])
@jwt_required()
def runtime_metrics():
    """运行期可观测：BLIP 任务健康、缓存命中与估计零向量风险。"""
    root = _detection_root()
    cdir = _blip_cache_dir_for_write(root)
    ready_files = 0
    try:
        ready_files = len(list(cdir.glob("*.pt")))
    except OSError:
        ready_files = 0
    with BLIP_TASK_LOCK:
        tasks = list(BLIP_TASKS.values())
    pending = sum(1 for t in tasks if (t or {}).get("status") == "pending")
    failed = sum(1 for t in tasks if (t or {}).get("status") == "failed")
    done = sum(1 for t in tasks if (t or {}).get("status") == "ready")
    total = pending + failed + done
    fail_rate = (failed / total) if total else 0.0
    return jsonify(
        {
            "blip": {
                "cache_ready_files": ready_files,
                "task_total": total,
                "task_pending": pending,
                "task_failed": failed,
                "task_ready": done,
                "task_fail_rate": round(float(fail_rate), 4),
                "health": "warning" if fail_rate >= 0.2 else "ok",
            }
        }
    ), 200


@bp.route("/encode", methods=["POST"])
@jwt_required()
def encode_uploaded_video():
    """对 uploads/ 下已保存视频抽多模态特征，返回 feature_pt 供 /analyze 使用（首次可能较慢）。"""
    if not current_app.config.get("AUDIT_ENCODE_ENABLED", True):
        return jsonify({"error": "已关闭在线抽特征（AUDIT_ENCODE_ENABLED=0）"}), 403
    data = request.get_json(silent=True) or {}
    rel = (data.get("saved_rel_path") or data.get("video_rel_path") or "").strip()
    root = _detection_root()
    vpath = _video_path_allowed_for_encode(root, rel)
    if vpath is None:
        return jsonify(
            {"error": "路径无效：需为已上传且位于 uploads/ 下的视频相对路径（见上传接口返回的 saved_rel_path）"}
        ), 400

    rsys = str(root)
    if rsys not in sys.path:
        sys.path.insert(0, rsys)

    from preprocessing.pipeline import PreprocessConfig, run_single_video_encode

    out_dir = Path(str(current_app.config.get("AUDIT_ENCODE_OUTPUT_DIR", root / "data/audit_upload_features")))
    label_yaml = Path(str(current_app.config.get("AUDIT_LABEL_YAML", "")))
    if not label_yaml.is_file():
        return jsonify({"error": f"标签配置不存在: {label_yaml}"}), 500

    use_bert = bool(data.get("use_bert", True))
    enable_asr = bool(data.get("enable_asr_ocr", False))
    enc_ckpt = Path(str(current_app.config.get("AUDIT_PREPROCESS_ENCODER_CKPT", ""))).expanduser()
    cfg = PreprocessConfig(
        video_root=root,
        output_dir=out_dir.resolve(),
        label_yaml=label_yaml.resolve(),
        device=str(current_app.config.get("AUDIT_ENCODE_DEVICE", "cpu")),
        use_bert=use_bert,
        enable_asr_ocr=enable_asr,
        encoder_ckpt=enc_ckpt,
    )
    dur = _probe_duration_sec(vpath)
    sd = _long_video_soft_degrade(dur)
    if sd:
        cfg.fps_sample = min(float(cfg.fps_sample), float(sd["fps_sample_cap"]))
        cfg.max_frames = min(int(cfg.max_frames), int(sd["max_frames_cap"]))
        cfg.min_frames = min(int(cfg.min_frames), int(sd["min_frames_cap"]))
    try:
        with ENCODE_LOCK:
            rec = run_single_video_encode(vpath, cfg, label_override_id=0)
    except Exception as e:
        return jsonify({"error": f"encode failed: {e}"}), 500

    fp = Path(rec["feature_pt"]).resolve()
    try:
        rel_fp = str(fp.relative_to(root)).replace("\\", "/")
    except ValueError:
        rel_fp = str(fp).replace("\\", "/")
    rec["feature_pt"] = rel_fp
    ckpt_loaded = bool(enc_ckpt.is_file())
    blip = _enqueue_blip_cache(rec.get("rel_path") or rel)
    return jsonify(
        {
            "ok": True,
            "record": rec,
            "feature_pt": rel_fp,
            "video_id": rec.get("video_id"),
            "video_rel_path": rec.get("rel_path"),
            "blip": blip,
            "preprocess_encoder_ckpt": str(enc_ckpt.resolve() if enc_ckpt.parts else enc_ckpt),
            "preprocess_encoder_ckpt_loaded": ckpt_loaded,
            "video_duration_sec": round(float(dur), 2) if dur is not None else None,
            "soft_degrade": sd,
            "encode_sampling_used": {
                "frame_sampling": cfg.frame_sampling,
                "fps_sample": cfg.fps_sample,
                "min_frames": cfg.min_frames,
                "max_frames": cfg.max_frames,
            },
            "hint": "已生成特征；可调用 /api/audit/analyze 或在前端使用「提取并检测」完成热力图与时间轴。"
            + (
                ""
                if ckpt_loaded
                else " 注意：未加载 preprocess_encoders.pt，推理可能与训练特征不一致；请配置 AUDIT_PREPROCESS_ENCODER_CKPT。"
            ),
        }
    ), 200


def register_audit_static(app):
    """挂载 /audit 到静态目录，便于直接打开页面。"""
    static_dir = Path(app.config.get("AUDIT_STATIC_DIR", Path(__file__).resolve().parents[1] / "static"))
    static_dir.mkdir(parents=True, exist_ok=True)

    @app.route("/audit")
    def audit_page():
        return send_from_directory(static_dir, "audit.html")
