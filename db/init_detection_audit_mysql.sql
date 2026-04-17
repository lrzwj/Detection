-- 在 MySQL 中执行一次即可（默认库名与 backend/config.py 中 MYSQL_DATABASE 一致）
CREATE DATABASE IF NOT EXISTS detection_audit
  CHARACTER SET utf8mb4
  COLLATE utf8mb4_unicode_ci;

-- 表结构由 Flask-SQLAlchemy db.create_all() 自动创建，无需手工建 users / audit_logs 等。
