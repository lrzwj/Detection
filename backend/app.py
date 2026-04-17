import sys
from pathlib import Path

_BACKEND_DIR = Path(__file__).resolve().parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from flask import Flask
from flask_cors import CORS
from config import Config
from extensions import db, jwt, init_mongo


def create_app():
    app = Flask(__name__)
    app.config.from_object(Config)

    # 初始化扩展
    db.init_app(app)
    jwt.init_app(app)
    # CORS：允许前端域名访问
    CORS(app, resources={r"/api/*": {"origins": app.config.get("CORS_ORIGINS", [])}})

    # Mongo
    init_mongo(app)

    # 蓝图注册
    from api.routes_health import bp as health_bp
    app.register_blueprint(health_bp)

    from api.routes_auth import bp as auth_bp
    app.register_blueprint(auth_bp)

    from api.routes_audit import bp as audit_bp, register_audit_static
    app.register_blueprint(audit_bp)
    register_audit_static(app)

    # 运行时准备（如上传目录）
    _prepare_runtime(app)

    with app.app_context():
        import models.audit_log  # noqa: F401 — 注册 ORM 表
        import models.user  # noqa: F401
        import models.video_upload  # noqa: F401
        db.create_all()
        _seed_default_users(app)

    return app


def _seed_default_users(app):
    from models.user import User

    if User.query.count() > 0:
        return
    admin = User(username="admin", role="admin")
    admin.set_password(str(app.config.get("AUDIT_SEED_ADMIN_PASSWORD", "admin123")))
    demo = User(username="user", role="user")
    demo.set_password(str(app.config.get("AUDIT_SEED_USER_PASSWORD", "user123")))
    db.session.add_all([admin, demo])
    db.session.commit()


def _prepare_runtime(app: Flask):
    import os
    upload_dir = app.config.get("UPLOAD_DIR")
    os.makedirs(upload_dir, exist_ok=True)


# 开发调试：python app.py（单线程，不适合多人同时刷接口）
# 毕设答辩多人挂页：在 backend 目录执行 python run_waitress.py
if __name__ == "__main__":
    application = create_app()
    application.run(host="0.0.0.0", port=application.config.get("BACKEND_PORT", 5000), debug=True)