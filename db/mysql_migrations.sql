-- 创建用户表
CREATE TABLE IF NOT EXISTS user (
  id BIGINT PRIMARY KEY AUTO_INCREMENT,
  username VARCHAR(64) NOT NULL UNIQUE,
  password_hash VARCHAR(255) NOT NULL,
  role ENUM('admin','user') NOT NULL DEFAULT 'user',
  created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  last_login_time DATETIME NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- 创建视频表
CREATE TABLE IF NOT EXISTS video (
  id BIGINT PRIMARY KEY AUTO_INCREMENT,
  user_id BIGINT NOT NULL,
  video_url VARCHAR(512) NOT NULL,
  format VARCHAR(16) NOT NULL,
  duration FLOAT NULL,
  size BIGINT NULL,
  upload_time DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  preprocess_status ENUM('pending','processing','done','failed') NOT NULL DEFAULT 'pending',
  INDEX idx_video_upload_status (upload_time, preprocess_status),
  CONSTRAINT fk_video_user FOREIGN KEY (user_id) REFERENCES user(id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- 创建审核结果表
CREATE TABLE IF NOT EXISTS audit_result (
  id BIGINT PRIMARY KEY AUTO_INCREMENT,
  video_id BIGINT NOT NULL,
  audit_time DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  violation_category VARCHAR(64) NOT NULL,
  confidence FLOAT NOT NULL,
  high_risk_segments JSON NULL,
  audit_status ENUM('待审核','已通过','已驳回') NOT NULL DEFAULT '待审核',
  INDEX idx_audit_video_time (video_id, audit_time),
  CONSTRAINT fk_audit_video FOREIGN KEY (video_id) REFERENCES video(id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;