from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np


def probe_video(path: Path) -> dict:
    """OpenCV 校验可读并返回 fps、帧数、宽高。"""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    cap.release()
    return {"fps": float(fps), "frame_count": n, "width": w, "height": h}


def _sample_indices_cover_full(
    frame_count: int,
    native_fps: float,
    fps_sample: float,
    min_frames: int,
    max_frames: int,
) -> list[int]:
    """
    生成覆盖全时长的采样下标：
    - 目标数量≈duration*fps_sample，但不超过 max_frames
    - 在 [0, frame_count-1] 上均匀分布，避免长视频只看前段
    """
    if frame_count <= 0 or max_frames <= 0:
        return []
    duration = frame_count / max(native_fps, 1e-6)
    approx = int(round(duration * max(fps_sample, 0.1)))
    n = max(1, min(max_frames, max(min_frames, approx)))
    if n >= frame_count:
        return list(range(frame_count))
    if n == 1:
        return [0]
    # linspace 等距采样到整数帧下标
    idxs = np.linspace(0, frame_count - 1, num=n, dtype=np.int64).tolist()
    # 去重后保持有序（极短视频时可能出现重复）
    out: list[int] = []
    last = -1
    for x in idxs:
        i = int(x)
        if i != last:
            out.append(i)
            last = i
    return out


def _target_frame_count(
    frame_count: int,
    native_fps: float,
    fps_sample: float,
    min_frames: int,
    max_frames: int,
) -> int:
    if frame_count <= 0 or max_frames <= 0:
        return 0
    duration = frame_count / max(native_fps, 1e-6)
    approx = int(round(duration * max(fps_sample, 0.1)))
    return max(1, min(max_frames, max(min_frames, approx)))


def _merge_unique_sorted(items: list[int], max_idx: int) -> list[int]:
    out: list[int] = []
    seen: set[int] = set()
    for x in sorted(items):
        i = int(max(0, min(max_idx, x)))
        if i in seen:
            continue
        seen.add(i)
        out.append(i)
    return out


def _sample_indices_keyframe_priority(
    cap: cv2.VideoCapture,
    frame_count: int,
    native_fps: float,
    fps_sample: float,
    min_frames: int,
    max_frames: int,
) -> list[int]:
    """
    关键帧优先采样：
    1) 扫描候选帧，按相邻灰度差分打分，取变化明显的关键帧；
    2) 若关键帧数量不足，自动用全时长均匀帧补齐到目标数量。
    """
    if frame_count <= 0 or max_frames <= 0:
        return []
    if frame_count <= max_frames:
        return list(range(frame_count))

    target_n = _target_frame_count(frame_count, native_fps, fps_sample, min_frames, max_frames)
    scan_step = max(1, frame_count // max(1, max_frames * 10))
    candidates = list(range(0, frame_count, scan_step))
    if candidates[-1] != frame_count - 1:
        candidates.append(frame_count - 1)

    prev_gray: np.ndarray | None = None
    scored: list[tuple[float, int]] = []
    for idx in candidates:
        cap.set(cv2.CAP_PROP_POS_FRAMES, float(idx))
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if prev_gray is None:
            score = 0.0
        else:
            score = float(np.mean(cv2.absdiff(gray, prev_gray)))
        scored.append((score, idx))
        prev_gray = gray

    if not scored:
        return _sample_indices_cover_full(frame_count, native_fps, fps_sample, min_frames, target_n)

    # 先取变化分最高的一批，避免取到过于相邻的帧
    scored.sort(key=lambda x: x[0], reverse=True)
    min_gap = max(1, frame_count // max(1, target_n * 2))
    selected: list[int] = []
    for _, idx in scored:
        if all(abs(idx - s) >= min_gap for s in selected):
            selected.append(idx)
            if len(selected) >= target_n:
                break

    # 数量不足则用均匀采样补齐，确保“抽取足够多帧”
    if len(selected) < target_n:
        fill = _sample_indices_cover_full(frame_count, native_fps, fps_sample, min_frames, target_n)
        selected = _merge_unique_sorted(selected + fill, frame_count - 1)[:target_n]
    else:
        selected = _merge_unique_sorted(selected, frame_count - 1)[:target_n]
    return selected


def _sample_indices_hybrid_lite(
    cap: cv2.VideoCapture,
    frame_count: int,
    native_fps: float,
    fps_sample: float,
    min_frames: int,
    max_frames: int,
) -> list[int]:
    """
    Hybrid-Lite:
    - 一部分均匀覆盖，保证不漏全局语义；
    - 一部分基于帧差分的高变化帧，提升事件命中。
    """
    target_n = _target_frame_count(frame_count, native_fps, fps_sample, min_frames, max_frames)
    if target_n <= 0:
        return []
    if frame_count <= target_n:
        return list(range(frame_count))

    n_uniform = max(4, target_n // 3)
    n_motion = max(0, target_n - n_uniform)
    uniform = _sample_indices_cover_full(frame_count, native_fps, fps_sample, n_uniform, n_uniform)

    scan_step = max(1, frame_count // max(1, target_n * 10))
    candidates = list(range(0, frame_count, scan_step))
    if candidates[-1] != frame_count - 1:
        candidates.append(frame_count - 1)

    prev_gray: np.ndarray | None = None
    scored: list[tuple[float, int]] = []
    for idx in candidates:
        cap.set(cv2.CAP_PROP_POS_FRAMES, float(idx))
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        score = 0.0 if prev_gray is None else float(np.mean(cv2.absdiff(gray, prev_gray)))
        scored.append((score, idx))
        prev_gray = gray

    motion: list[int] = []
    if scored and n_motion > 0:
        scored.sort(key=lambda x: x[0], reverse=True)
        min_gap = max(1, frame_count // max(1, target_n * 2))
        for _, idx in scored:
            if any(abs(idx - u) < min_gap for u in uniform):
                continue
            if any(abs(idx - m) < min_gap for m in motion):
                continue
            motion.append(idx)
            if len(motion) >= n_motion:
                break

    merged = _merge_unique_sorted(uniform + motion, frame_count - 1)
    if len(merged) < target_n:
        fill = _sample_indices_cover_full(frame_count, native_fps, fps_sample, target_n, target_n)
        merged = _merge_unique_sorted(merged + fill, frame_count - 1)
    return merged[:target_n]


def extract_keyframes(
    path: Path,
    fps_sample: float = 1.0,
    min_frames: int = 24,
    max_frames: int = 32,
    sampling: str = "hybrid_lite",
) -> list[np.ndarray]:
    """抽帧（BGR uint8）：支持 uniform / keyframe，关键帧不足时自动补齐。"""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频: {path}")
    native_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if native_fps <= 0:
        native_fps = 25.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    mode = str(sampling).lower()
    if mode == "uniform":
        targets = _sample_indices_cover_full(frame_count, native_fps, fps_sample, min_frames, max_frames)
    elif mode == "keyframe":
        targets = _sample_indices_keyframe_priority(
            cap,
            frame_count,
            native_fps,
            fps_sample,
            min_frames,
            max_frames,
        )
    elif mode == "hybrid_lite":
        targets = _sample_indices_hybrid_lite(
            cap,
            frame_count,
            native_fps,
            fps_sample,
            min_frames,
            max_frames,
        )
    else:
        raise ValueError(f"unknown sampling mode: {sampling}")

    frames: list[np.ndarray] = []
    for idx in targets:
        cap.set(cv2.CAP_PROP_POS_FRAMES, float(idx))
        ok, frame = cap.read()
        if ok and frame is not None:
            frames.append(frame)
    cap.release()
    return frames


def extract_keyframes_with_timestamps(
    path: Path,
    fps_sample: float = 1.0,
    min_frames: int = 24,
    max_frames: int = 32,
    sampling: str = "hybrid_lite",
) -> list[tuple[float, np.ndarray]]:
    """与 extract_keyframes 相同策略，返回 (时间秒, BGR 帧)，用于时间轴/热力图。"""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频: {path}")
    native_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if native_fps <= 0:
        native_fps = 25.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    mode = str(sampling).lower()
    if mode == "uniform":
        targets = _sample_indices_cover_full(frame_count, native_fps, fps_sample, min_frames, max_frames)
    elif mode == "keyframe":
        targets = _sample_indices_keyframe_priority(
            cap,
            frame_count,
            native_fps,
            fps_sample,
            min_frames,
            max_frames,
        )
    elif mode == "hybrid_lite":
        targets = _sample_indices_hybrid_lite(
            cap,
            frame_count,
            native_fps,
            fps_sample,
            min_frames,
            max_frames,
        )
    else:
        raise ValueError(f"unknown sampling mode: {sampling}")

    out: list[tuple[float, np.ndarray]] = []
    for idx in targets:
        cap.set(cv2.CAP_PROP_POS_FRAMES, float(idx))
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        t_sec = idx / native_fps
        out.append((float(t_sec), frame))
    cap.release()
    return out


def extract_audio_wav(video_path: Path, sample_rate: int = 16000) -> Path | None:
    """使用 imageio-ffmpeg 自带的 ffmpeg 将音轨导出为单声道 WAV；无音轨或失败则返回 None。"""
    try:
        import imageio_ffmpeg as ioff
    except ImportError:
        return None

    ffmpeg = ioff.get_ffmpeg_exe()
    tmp = Path(tempfile.mkstemp(suffix=".wav")[1])
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        str(sample_rate),
        "-ac",
        "1",
        "-y",
        str(tmp),
    ]
    def _safe_unlink(p: Path) -> None:
        try:
            p.unlink(missing_ok=True)
        except OSError:
            # Windows 上偶发文件句柄尚未释放，保留临时文件避免中断主流程
            pass

    try:
        subprocess.run(cmd, check=True, capture_output=True, timeout=600)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, FileNotFoundError):
        if tmp.exists():
            _safe_unlink(tmp)
        return None
    if not tmp.exists() or tmp.stat().st_size < 64:
        _safe_unlink(tmp)
        return None
    return tmp


def center_roi_crop(bgr: np.ndarray, scale: float = 0.85) -> np.ndarray:
    """简化 RoI：取画面中心 scale 比例区域，对齐开题报告中「聚焦核心区域」的落地版本。"""
    h, w = bgr.shape[:2]
    ch, cw = int(h * scale), int(w * scale)
    y0 = max((h - ch) // 2, 0)
    x0 = max((w - cw) // 2, 0)
    return bgr[y0 : y0 + ch, x0 : x0 + cw]
