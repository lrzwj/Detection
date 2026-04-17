from flask import Blueprint, jsonify, current_app

bp = Blueprint("health", __name__, url_prefix="/api")


@bp.route("/health", methods=["GET"])
def health():
    # 简单返回服务状态与配置摘要，便于前端检查
    cfg = current_app.config
    return jsonify({
        "status": "ok",
        "env": cfg.get("APP_ENV"),
        "db": "ok" if cfg.get("SQLALCHEMY_DATABASE_URI") else "missing",
        "mongo": "ok" if cfg.get("MONGO_URI") else "missing",
        "cors_origins": cfg.get("CORS_ORIGINS", []),
        "version": "0.1.0",
        "audit_status_path": "/api/audit/status",
    }), 200