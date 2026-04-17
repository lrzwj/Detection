"""登录、注册、当前用户（JWT）。"""

from __future__ import annotations

from flask import Blueprint, current_app, jsonify, request
from flask_jwt_extended import create_access_token, get_jwt_identity, jwt_required

from extensions import db
from models.user import User
from models.video_upload import VideoUpload

bp = Blueprint("auth", __name__, url_prefix="/api/auth")


def _get_admin() -> User | None:
    uid = int(get_jwt_identity())
    u = db.session.get(User, uid)
    if not u or u.role != "admin":
        return None
    return u


@bp.route("/login", methods=["POST"])
def login():
    data = request.get_json(silent=True) or {}
    username = (data.get("username") or "").strip()
    password = data.get("password") or ""
    user = User.query.filter_by(username=username).first()
    if not user or not user.check_password(password):
        return jsonify({"error": "用户名或密码错误"}), 401
    token = create_access_token(
        identity=str(user.id),
        additional_claims={"role": user.role, "username": user.username},
    )
    return jsonify({"access_token": token, "user": user.to_dict()}), 200


@bp.route("/register", methods=["POST"])
def register():
    if not current_app.config.get("AUDIT_OPEN_REGISTER", True):
        return jsonify({"error": "已关闭自助注册"}), 403
    data = request.get_json(silent=True) or {}
    username = (data.get("username") or "").strip()
    password = data.get("password") or ""
    if len(username) < 2 or len(username) > 64:
        return jsonify({"error": "用户名长度 2～64"}), 400
    if len(password) < 4:
        return jsonify({"error": "密码至少 4 位"}), 400
    if User.query.filter_by(username=username).first():
        return jsonify({"error": "用户名已存在"}), 409
    user = User(username=username, role="user")
    user.set_password(password)
    db.session.add(user)
    db.session.commit()
    token = create_access_token(
        identity=str(user.id),
        additional_claims={"role": user.role, "username": user.username},
    )
    return jsonify({"access_token": token, "user": user.to_dict()}), 201


@bp.route("/me", methods=["GET"])
@jwt_required()
def me():
    uid = int(get_jwt_identity())
    user = db.session.get(User, uid)
    if not user:
        return jsonify({"error": "用户不存在"}), 404
    return jsonify(user.to_dict()), 200


@bp.route("/users", methods=["GET"])
@jwt_required()
def list_users():
    """管理员：用户列表（用户管理 / RBAC）。"""
    if not _get_admin():
        return jsonify({"error": "需要管理员权限"}), 403
    rows = User.query.order_by(User.id.asc()).all()
    return jsonify({"items": [u.to_dict() for u in rows]}), 200


@bp.route("/users", methods=["POST"])
@jwt_required()
def admin_create_user():
    """管理员：新建用户（增）。"""
    if not _get_admin():
        return jsonify({"error": "需要管理员权限"}), 403
    data = request.get_json(silent=True) or {}
    username = (data.get("username") or "").strip()
    password = data.get("password") or ""
    role = (data.get("role") or "user").strip()
    if role not in ("admin", "user"):
        return jsonify({"error": "role 须为 admin 或 user"}), 400
    if len(username) < 2 or len(username) > 64:
        return jsonify({"error": "用户名长度 2～64"}), 400
    if len(password) < 4:
        return jsonify({"error": "密码至少 4 位"}), 400
    if User.query.filter_by(username=username).first():
        return jsonify({"error": "用户名已存在"}), 409
    u = User(username=username, role=role)
    u.set_password(password)
    db.session.add(u)
    db.session.commit()
    return jsonify({"user": u.to_dict()}), 201


@bp.route("/users/<int:target_id>", methods=["PATCH"])
@jwt_required()
def admin_update_user(target_id: int):
    """管理员：改角色、重置密码（改）。"""
    admin = _get_admin()
    if not admin:
        return jsonify({"error": "需要管理员权限"}), 403
    target = db.session.get(User, target_id)
    if not target:
        return jsonify({"error": "用户不存在"}), 404
    data = request.get_json(silent=True) or {}
    if "role" in data:
        new_role = (data.get("role") or "").strip()
        if new_role not in ("admin", "user"):
            return jsonify({"error": "无效角色"}), 400
        if target.role == "admin" and new_role == "user":
            n_admins = User.query.filter_by(role="admin").count()
            if n_admins <= 1:
                return jsonify({"error": "至少保留一名管理员"}), 400
        target.role = new_role
    if data.get("password") is not None and str(data.get("password")) != "":
        pw = str(data["password"])
        if len(pw) < 4:
            return jsonify({"error": "密码至少 4 位"}), 400
        target.set_password(pw)
    db.session.commit()
    return jsonify({"ok": True, "user": target.to_dict()}), 200


@bp.route("/users/<int:target_id>", methods=["DELETE"])
@jwt_required()
def admin_delete_user(target_id: int):
    """管理员：删除用户（删）；不可删自己、不可删唯一管理员、有上传记录时不可删。"""
    admin = _get_admin()
    if not admin:
        return jsonify({"error": "需要管理员权限"}), 403
    if target_id == admin.id:
        return jsonify({"error": "不能删除当前登录账号"}), 400
    target = db.session.get(User, target_id)
    if not target:
        return jsonify({"error": "用户不存在"}), 404
    if target.role == "admin" and User.query.filter_by(role="admin").count() <= 1:
        return jsonify({"error": "至少保留一名管理员"}), 400
    if VideoUpload.query.filter_by(user_id=target.id).first() is not None:
        return jsonify({"error": "该用户存在上传记录，无法删除"}), 400
    db.session.delete(target)
    db.session.commit()
    return jsonify({"ok": True}), 200
