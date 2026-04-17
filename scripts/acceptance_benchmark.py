#!/usr/bin/env python3
"""
验收技术指标快速压测（登录响应、检测接口响应、并发能力）。

默认使用已存在的演示账号：admin/admin123。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed


def _post_json(url: str, payload: dict, headers: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="POST")
    req.add_header("Content-Type", "application/json")
    for k, v in (headers or {}).items():
        req.add_header(k, v)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = resp.read().decode("utf-8", errors="ignore")
            return int(resp.status), json.loads(body) if body else {}
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="ignore")
        try:
            return int(e.code), json.loads(body) if body else {}
        except json.JSONDecodeError:
            return int(e.code), {"error": body[:400]}


def _get_json(url: str, headers: dict | None = None) -> tuple[int, dict]:
    req = urllib.request.Request(url, method="GET")
    for k, v in (headers or {}).items():
        req.add_header(k, v)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = resp.read().decode("utf-8", errors="ignore")
            return int(resp.status), json.loads(body) if body else {}
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="ignore")
        try:
            return int(e.code), json.loads(body) if body else {}
        except json.JSONDecodeError:
            return int(e.code), {"error": body[:400]}


def _p95_ms(values: list[float]) -> float:
    if not values:
        return 0.0
    arr = sorted(values)
    idx = int(round((len(arr) - 1) * 0.95))
    return arr[idx]


def main() -> int:
    ap = argparse.ArgumentParser(description="验收技术指标压测")
    ap.add_argument("--base", default="http://127.0.0.1:5000")
    ap.add_argument("--username", default="admin")
    ap.add_argument("--password", default="admin123")
    ap.add_argument("--concurrency", type=int, default=10, help="并发用户数（技术指标建议 >=10）")
    ap.add_argument("--requests", type=int, default=30, help="检测接口请求总数")
    args = ap.parse_args()

    base = args.base.rstrip("/")
    login_url = f"{base}/api/auth/login"
    status_url = f"{base}/api/audit/status"
    predict_url = f"{base}/api/audit/predict"

    # 1) 登录耗时
    t0 = time.perf_counter()
    code, body = _post_json(login_url, {"username": args.username, "password": args.password})
    t_login = (time.perf_counter() - t0) * 1000.0
    if code != 200 or "access_token" not in body:
        print(json.dumps({"ok": False, "stage": "login", "code": code, "body": body}, ensure_ascii=False))
        return 1
    token = body["access_token"]
    auth_h = {"Authorization": f"Bearer {token}"}

    # 2) 状态接口并发压测（代表轻接口响应）
    def _hit_status() -> tuple[bool, float]:
        s0 = time.perf_counter()
        c, _ = _get_json(status_url, headers=auth_h)
        dt = (time.perf_counter() - s0) * 1000.0
        return (c == 200), dt

    status_lat: list[float] = []
    status_ok = 0
    with ThreadPoolExecutor(max_workers=max(1, int(args.concurrency))) as ex:
        futs = [ex.submit(_hit_status) for _ in range(max(1, int(args.requests)))]
        for f in as_completed(futs):
            ok, dt = f.result()
            status_lat.append(dt)
            status_ok += int(ok)

    # 3) 预测接口并发压测：自动从 train.jsonl 找一条 feature_pt
    sample_feature = ""
    train_jsonl = Path("e:/Detection/data/processed_asr_ocr_full/train.jsonl")
    if train_jsonl.is_file():
        with train_jsonl.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                try:
                    o = json.loads(s)
                except json.JSONDecodeError:
                    continue
                p = str(o.get("feature_pt") or "")
                if p and Path(p).is_file():
                    sample_feature = p
                    break
    if not sample_feature:
        print(json.dumps({"ok": False, "stage": "predict", "error": "no_valid_feature_pt_found"}, ensure_ascii=False))
        return 1

    def _hit_predict() -> tuple[bool, float]:
        s0 = time.perf_counter()
        c, _ = _post_json(predict_url, {"feature_pt": sample_feature}, headers=auth_h)
        dt = (time.perf_counter() - s0) * 1000.0
        return (c == 200), dt

    pred_lat: list[float] = []
    pred_ok = 0
    with ThreadPoolExecutor(max_workers=max(1, int(args.concurrency))) as ex:
        futs = [ex.submit(_hit_predict) for _ in range(max(1, int(args.requests)))]
        for f in as_completed(futs):
            ok, dt = f.result()
            pred_lat.append(dt)
            pred_ok += int(ok)

    report = {
        "ok": True,
        "base": base,
        "concurrency": int(args.concurrency),
        "requests": int(args.requests),
        "login_latency_ms": round(t_login, 2),
        "status": {
            "success": status_ok,
            "total": len(status_lat),
            "success_rate": round(status_ok / max(1, len(status_lat)), 4),
            "avg_ms": round(statistics.mean(status_lat), 2) if status_lat else 0.0,
            "p95_ms": round(_p95_ms(status_lat), 2),
        },
        "predict": {
            "success": pred_ok,
            "total": len(pred_lat),
            "success_rate": round(pred_ok / max(1, len(pred_lat)), 4),
            "avg_ms": round(statistics.mean(pred_lat), 2) if pred_lat else 0.0,
            "p95_ms": round(_p95_ms(pred_lat), 2),
        },
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
