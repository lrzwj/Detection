"""
时间轴 / 热力图用风险曲线：不依赖训练好的逐帧分类器，用画面运动与清晰度变化作代理信号，
再与「整段视频」模型给出的非安全类概率融合，供前端热力图与违规时段展示。

论文中可表述为：粗粒度帧级显著性 + 全局多模态审核分数的后融合（可后续替换为专用时序头）。
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from preprocessing.video_io import extract_keyframes_with_timestamps, probe_video  # noqa: E402


def _normalize(xs: list[float]) -> list[float]:
    if not xs:
        return []
    lo, hi = min(xs), max(xs)
    if hi - lo < 1e-8:
        return [0.5 for _ in xs]
    return [(x - lo) / (hi - lo) for x in xs]


def compute_frame_proxy_scores(frames_times: list[tuple[float, np.ndarray]]) -> list[float]:
    """每帧：相邻帧灰度差分 + Laplacian 方差（变化/边缘丰富度），越大越「有事件」。"""
    raw: list[float] = []
    prev: np.ndarray | None = None
    for _t, bgr in frames_times:
        g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        g = cv2.resize(g, (160, 90), interpolation=cv2.INTER_AREA)
        lap_var = float(cv2.Laplacian(g, cv2.CV_64F).var())
        if prev is None:
            motion = 0.0
        else:
            motion = float(np.mean(np.abs(g.astype(np.float32) - prev.astype(np.float32))) / 255.0)
        prev = g
        raw.append(motion * 2.0 + min(lap_var / 400.0, 1.5))
    return _normalize(raw)


def build_timeline(
    video_path: Path,
    global_violation_prob: float,
    fps_sample: float = 1.0,
    max_frames: int = 32,
    blend_global: float = 0.55,
    peak_threshold: float = 0.62,
    merge_gap_sec: float = 1.6,
    min_segment_sec: float = 0.8,
) -> dict:
    """
    global_violation_prob: 建议用 1 - probs[0]（非「正常合规」概率）。
    blend_global: 越大越信任全局模型，越小越强调帧级代理。
    peak_threshold: 超过则标为疑似违规时段（相邻点合并）。
    """
    meta = probe_video(video_path)
    duration = float(meta["frame_count"]) / max(meta["fps"], 1e-6) if meta.get("frame_count") else 0.0

    frames_times = extract_keyframes_with_timestamps(video_path, fps_sample=fps_sample, max_frames=max_frames)
    if not frames_times:
        return {
            "duration_sec": round(duration, 2),
            "global_violation_prob": float(global_violation_prob),
            "points": [],
            "segments": [],
            "heatmap": [],
        }

    proxy = compute_frame_proxy_scores(frames_times)
    gv = float(np.clip(global_violation_prob, 0.0, 1.0))
    blend = float(np.clip(blend_global, 0.0, 1.0))
    risks = [blend * gv + (1.0 - blend) * p for p in proxy]
    risks = [float(np.clip(r, 0.0, 1.0)) for r in risks]

    points = []
    for (t_sec, _frame), r in zip(frames_times, risks):
        points.append(
            {
                "t": round(t_sec, 2),
                "risk": round(r, 4),
                "flag": "review" if r >= peak_threshold else "ok",
            }
        )

    segments: list[dict] = []
    i = 0
    n = len(risks)
    while i < n:
        if risks[i] < peak_threshold:
            i += 1
            continue
        j = i
        while j < n and risks[j] >= peak_threshold:
            j += 1
        seg_risk = max(risks[i:j])
        segments.append(
            {
                "t_start": round(frames_times[i][0], 2),
                "t_end": round(frames_times[j - 1][0], 2),
                "max_risk": round(float(seg_risk), 4),
                "type": "suspected_violation",
            }
        )
        i = j

    # 段级去碎片：近邻段合并 + 过滤过短段，减少前端视觉噪声
    mg = max(0.0, float(merge_gap_sec))
    min_seg = max(0.0, float(min_segment_sec))
    merged: list[dict] = []
    for seg in segments:
        if merged and (float(seg["t_start"]) - float(merged[-1]["t_end"])) <= mg:
            merged[-1]["t_end"] = round(float(seg["t_end"]), 2)
            merged[-1]["max_risk"] = round(max(float(merged[-1]["max_risk"]), float(seg["max_risk"])), 4)
            continue
        merged.append(dict(seg))
    if min_seg > 0.0:
        merged = [s for s in merged if (float(s["t_end"]) - float(s["t_start"])) >= min_seg]

    return {
        "duration_sec": round(duration, 2),
        "global_violation_prob": gv,
        "blend_global": blend,
        "peak_threshold": peak_threshold,
        "points": points,
        "segments": merged,
        "heatmap": [p["risk"] for p in points],
    }
