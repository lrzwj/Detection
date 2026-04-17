import os
from datetime import timedelta
from pathlib import Path
from typing import List
from urllib.parse import quote_plus

from sqlalchemy.pool import NullPool, QueuePool

_BACKEND_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _BACKEND_DIR.parent


def _default_database_uri() -> str:
    """优先环境变量 SQLALCHEMY_DATABASE_URI；否则默认本机 MySQL（root/123456，库 detection_audit）。"""
    explicit = os.getenv("SQLALCHEMY_DATABASE_URI", "").strip()
    if explicit:
        return explicit
    user = os.getenv("MYSQL_USER", "root")
    password = os.getenv("MYSQL_PASSWORD", "123456")
    host = os.getenv("MYSQL_HOST", "127.0.0.1")
    port = os.getenv("MYSQL_PORT", "3306")
    database = os.getenv("MYSQL_DATABASE", "detection_audit")
    return (
        f"mysql+pymysql://{quote_plus(user)}:{quote_plus(password)}"
        f"@{host}:{port}/{database}?charset=utf8mb4"
    )


_SQL_URI = _default_database_uri()


def _default_audit_preprocess_encoder_ckpt() -> str:
    """
    在线抽特征须与离线 manifest 使用同一套 Mel/帧 CNN + 投影权重。
    未设置环境变量时：优先使用 AUDIT_MODEL_PATH 同级的数据集目录下的 preprocess_encoders.pt，
    再尝试常见 data 子目录下已存在的文件。
    """
    explicit = os.getenv("AUDIT_PREPROCESS_ENCODER_CKPT", "").strip()
    if explicit:
        return explicit
    model_default = str(_PROJECT_ROOT / "data/processed_asr_dedup/am3_v0/am3_best.pt")
    model_p = Path(os.getenv("AUDIT_MODEL_PATH", model_default)).expanduser()
    candidates: list[Path] = []
    try:
        mp = model_p.resolve()
        if mp.is_file():
            candidates.append(mp.parent.parent / "preprocess_encoders.pt")
    except OSError:
        pass
    for rel in (
        _PROJECT_ROOT / "data/processed_asr_ocr_full/preprocess_encoders.pt",
        _PROJECT_ROOT / "data/processed_asr_dedup/preprocess_encoders.pt",
        _PROJECT_ROOT / "data/processed/preprocess_encoders.pt",
    ):
        candidates.append(rel)
    seen: set[str] = set()
    for p in candidates:
        try:
            key = str(p.resolve())
        except OSError:
            key = str(p)
        if key in seen:
            continue
        seen.add(key)
        if p.is_file():
            return str(p)
    try:
        if model_p.is_file():
            return str(model_p.resolve().parent.parent / "preprocess_encoders.pt")
    except OSError:
        pass
    return str(_PROJECT_ROOT / "data/processed_asr_ocr_full/preprocess_encoders.pt")


def _split_origins(value: str) -> List[str]:
    if not value:
        return []
    return [v.strip() for v in value.split(",") if v.strip()]


class Config:
    # 默认 MySQL（见 _default_database_uri）；若改回 SQLite 请设置 SQLALCHEMY_DATABASE_URI=sqlite:///...
    SQLALCHEMY_DATABASE_URI = _SQL_URI
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    SQLALCHEMY_ENGINE_OPTIONS = (
        {"connect_args": {"check_same_thread": False, "timeout": 60}, "poolclass": NullPool}
        if "sqlite" in _SQL_URI.lower()
        else {
            "poolclass": QueuePool,
            "pool_pre_ping": True,
            "pool_size": int(os.getenv("SQLALCHEMY_POOL_SIZE", "20")),
            "max_overflow": int(os.getenv("SQLALCHEMY_MAX_OVERFLOW", "40")),
        }
    )

    # JWT
    JWT_SECRET_KEY = os.getenv("JWT_SECRET_KEY", "change_me_dev")
    JWT_ACCESS_TOKEN_EXPIRES = timedelta(hours=int(os.getenv("JWT_EXPIRE_HOURS", "120")))
    # 首次空库时写入默认账号（仅当 users 表无数据时）
    AUDIT_SEED_ADMIN_PASSWORD = os.getenv("AUDIT_SEED_ADMIN_PASSWORD", "admin123")
    AUDIT_SEED_USER_PASSWORD = os.getenv("AUDIT_SEED_USER_PASSWORD", "user123")
    AUDIT_OPEN_REGISTER = os.getenv("AUDIT_OPEN_REGISTER", "1").strip().lower() not in ("0", "false", "no")
    # 分片上传单文件上限（字节）
    AUDIT_UPLOAD_MAX_BYTES = int(os.getenv("AUDIT_UPLOAD_MAX_BYTES", str(500 * 1024 * 1024)))
    # 短视频审核：时长限制（秒）
    AUDIT_UPLOAD_RECOMMENDED_MAX_SEC = int(os.getenv("AUDIT_UPLOAD_RECOMMENDED_MAX_SEC", "180"))  # 推荐 <=3 分钟
    AUDIT_UPLOAD_HARD_MAX_SEC = int(os.getenv("AUDIT_UPLOAD_HARD_MAX_SEC", "600"))  # 硬限制 <=10 分钟
    # 超过推荐时长后，自动降采样（软降级，加速处理）
    AUDIT_LONG_VIDEO_SOFT_DEGRADE_ENABLED = os.getenv("AUDIT_LONG_VIDEO_SOFT_DEGRADE_ENABLED", "1").strip().lower() not in (
        "0",
        "false",
        "no",
    )
    AUDIT_LONG_VIDEO_FPS_SAMPLE = float(os.getenv("AUDIT_LONG_VIDEO_FPS_SAMPLE", "0.55"))
    AUDIT_LONG_VIDEO_MAX_FRAMES = int(os.getenv("AUDIT_LONG_VIDEO_MAX_FRAMES", "24"))
    AUDIT_LONG_VIDEO_MIN_FRAMES = int(os.getenv("AUDIT_LONG_VIDEO_MIN_FRAMES", "10"))

    # CORS（含本机静态审核页常用端口）
    CORS_ORIGINS = _split_origins(
        os.getenv(
            "CORS_ORIGINS",
            "http://localhost:5173,http://127.0.0.1:5173,http://127.0.0.1:5000,http://localhost:5000",
        )
    )

    # MongoDB
    MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017/mtikguard")

    # 其他
    APP_ENV = os.getenv("APP_ENV", "development")
    BACKEND_PORT = int(os.getenv("BACKEND_PORT", "5000"))
    UPLOAD_DIR = os.getenv("UPLOAD_DIR", os.path.join(os.getcwd(), "uploads"))

    # 审核 / 推理（相对项目根）
    DETECTION_ROOT = os.getenv("DETECTION_ROOT", str(_PROJECT_ROOT))
    AUDIT_RULES_PATH = os.getenv("AUDIT_RULES_PATH", str(_BACKEND_DIR / "audit_rules.yaml"))
    AUDIT_STATIC_DIR = os.getenv("AUDIT_STATIC_DIR", str(_BACKEND_DIR / "static"))
    AUDIT_MODEL_KIND = os.getenv("AUDIT_MODEL_KIND", "strong")  # lite | strong
    AUDIT_MODEL_PATH = os.getenv(
        "AUDIT_MODEL_PATH",
        str(_PROJECT_ROOT / "data/processed_asr_dedup/am3_strong_itm_token/am3_strong_best.pt"),
    )
    # 可选：分别指定 lite/strong 权重；未设置时回退到 AUDIT_MODEL_PATH
    AUDIT_MODEL_PATH_LITE = os.getenv(
        "AUDIT_MODEL_PATH_LITE",
        str(_PROJECT_ROOT / "data/processed_asr_dedup/am3_video_plus800/am3_best.pt"),
    )
    AUDIT_MODEL_PATH_STRONG = os.getenv(
        "AUDIT_MODEL_PATH_STRONG",
        str(_PROJECT_ROOT / "data/processed_asr_dedup/am3_strong_itm_token/am3_strong_best.pt"),
    )
    AUDIT_N_CLASSES = int(os.getenv("AUDIT_N_CLASSES", "5"))
    AUDIT_DEVICE = os.getenv("AUDIT_DEVICE", "cpu")
    # 多语言 NLI 文本辅助（需 pip install transformers；无 ASR 文本时自动跳过）。关：AUDIT_TEXT_AUX_ENABLED=0
    AUDIT_TEXT_AUX_ENABLED = os.getenv("AUDIT_TEXT_AUX_ENABLED", "1").strip().lower() not in (
        "0",
        "false",
        "no",
    )
    # 有 ASR/OCR 文本时略提高文本辅助权重，减轻纯视觉偏置（无文本时自动仍用原 AM3）
    AUDIT_TEXT_AUX_WEIGHT = float(os.getenv("AUDIT_TEXT_AUX_WEIGHT", "0.38"))
    # softmax(logits / T)，T>1 压低过自信，通常 1.05～1.25；1.0 关闭
    AUDIT_SOFTMAX_TEMPERATURE = float(os.getenv("AUDIT_SOFTMAX_TEMPERATURE", "1.12"))
    # Strong 且未命中 BLIP 缓存时，给「正常」类 logit 加分，缓解零侧车向量带来的漂移（0 关闭）
    AUDIT_BLIP_MISS_SAFE_LOGIT_BONUS = float(os.getenv("AUDIT_BLIP_MISS_SAFE_LOGIT_BONUS", "0.38"))
    # Strong+侧车：向量目录。留空时，若存在「项目根/data/blip_cache」则自动使用
    AUDIT_BLIP_CACHE_DIR = os.getenv("AUDIT_BLIP_CACHE_DIR", "")
    # 侧车编码：blip | chinese_clip（须与离线 cache_blip_manifest 一致）
    AUDIT_BLIP_BACKEND = os.getenv("AUDIT_BLIP_BACKEND", "blip").strip().lower() or "blip"
    # 仅 BLIP-ITM：mean=对交叉注意力后文本序列做掩码均值（默认）；cls=仅取首 token
    AUDIT_BLIP_POOLING = os.getenv("AUDIT_BLIP_POOLING", "mean").strip().lower() or "mean"
    AUDIT_BLIP_MODEL_NAME = os.getenv(
        "AUDIT_BLIP_MODEL_NAME",
        "Salesforce/blip-itm-base-coco",
    ).strip() or "Salesforce/blip-itm-base-coco"
    AUDIT_BLIP_OUT_DIM = int(os.getenv("AUDIT_BLIP_OUT_DIM", "256"))
    AUDIT_BLIP_FPS_SAMPLE = float(os.getenv("AUDIT_BLIP_FPS_SAMPLE", "0.5"))
    AUDIT_BLIP_MAX_FRAMES = int(os.getenv("AUDIT_BLIP_MAX_FRAMES", "6"))
    # 分号或换行分隔；空则使用默认 deduped + full manifest + dedup clean
    AUDIT_MANIFEST_PATHS = os.getenv("AUDIT_MANIFEST_PATHS", "")
    # 将 predict / analyze 结果写入数据库（违规记录 audit_logs）
    AUDIT_LOG_ENABLED = os.getenv("AUDIT_LOG_ENABLED", "1").strip().lower() not in ("0", "false", "no")
    # 批量接口单请求上限
    AUDIT_BATCH_MAX = int(os.getenv("AUDIT_BATCH_MAX", "48"))
    # 上传后在线抽特征（慢，依赖 preprocessing + BERT；生产可关 AUDIT_ENCODE_ENABLED=0）
    AUDIT_ENCODE_ENABLED = os.getenv("AUDIT_ENCODE_ENABLED", "1").strip().lower() not in ("0", "false", "no")
    AUDIT_ENCODE_DEVICE = os.getenv("AUDIT_ENCODE_DEVICE", os.getenv("AUDIT_DEVICE", "cpu"))
    AUDIT_ENCODE_OUTPUT_DIR = os.getenv(
        "AUDIT_ENCODE_OUTPUT_DIR",
        str(_PROJECT_ROOT / "data/audit_upload_features"),
    )
    AUDIT_LABEL_YAML = os.getenv(
        "AUDIT_LABEL_YAML",
        str(_PROJECT_ROOT / "preprocessing/config/label_mapping.yaml"),
    )
    # 必须与生成训练用 feature .pt 的 output_dir 下 preprocess_encoders.pt 一致（未设 env 时按模型路径推断）
    AUDIT_PREPROCESS_ENCODER_CKPT = _default_audit_preprocess_encoder_ckpt()

    # DeepSeek（OpenAI 兼容 /v1/chat/completions）：仅向规则层追加关键词线索，不替代 AM3
    AUDIT_DEEPSEEK_ENABLED = os.getenv("AUDIT_DEEPSEEK_ENABLED", "0").strip().lower() in ("1", "true", "yes")
    DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "").strip()
    DEEPSEEK_API_BASE = os.getenv("DEEPSEEK_API_BASE", "https://api.deepseek.com").strip().rstrip("/") or "https://api.deepseek.com"
    DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat").strip() or "deepseek-chat"
    AUDIT_DEEPSEEK_TIMEOUT_SEC = float(os.getenv("AUDIT_DEEPSEEK_TIMEOUT_SEC", "12"))
    AUDIT_DEEPSEEK_MIN_CHARS = int(os.getenv("AUDIT_DEEPSEEK_MIN_CHARS", "15"))
    AUDIT_DEEPSEEK_MAX_CHARS = int(os.getenv("AUDIT_DEEPSEEK_MAX_CHARS", "3800"))
    AUDIT_DEEPSEEK_IN_BATCH = os.getenv("AUDIT_DEEPSEEK_IN_BATCH", "0").strip().lower() in ("1", "true", "yes")