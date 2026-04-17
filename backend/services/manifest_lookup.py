"""根据 feature_pt 在 manifest jsonl 中反查 rel_path / video_id（供 API 与前端自动带出视频路径）。"""

from __future__ import annotations

import json
from pathlib import Path


def _resolve_feat_key(root: Path, feature_pt: str | Path) -> str:
    p = Path(feature_pt)
    if not p.is_absolute():
        p = (root / p).resolve()
    else:
        p = p.resolve()
    return str(p).replace("\\", "/").lower()


def _load_maps(root: Path, manifest_paths: list[Path]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for mp in manifest_paths:
        if not mp.is_file():
            continue
        try:
            with mp.open("r", encoding="utf-8") as f:
                for line in f:
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        row = json.loads(s)
                    except json.JSONDecodeError:
                        continue
                    if "error" in row or "feature_pt" not in row:
                        continue
                    fp = row.get("feature_pt")
                    if not isinstance(fp, str) or not fp:
                        continue
                    key = _resolve_feat_key(root, fp)
                    rel = row.get("rel_path")
                    if not isinstance(rel, str) or not rel:
                        continue
                    out[key] = {
                        "video_id": row.get("video_id"),
                        "rel_path": rel.replace("\\", "/"),
                        "label_id": row.get("label_id"),
                        "label_name": row.get("label_name"),
                        "manifest_source": str(mp).replace("\\", "/"),
                    }
        except OSError:
            continue
    return out


_cache_key: tuple[str, ...] | None = None
_cache_map: dict[str, dict] | None = None


def lookup_feature_meta(feature_resolved: Path, root: Path, manifest_paths: list[Path]) -> dict | None:
    """feature_resolved 为已通过校验的绝对路径。"""
    global _cache_key, _cache_map
    paths_norm = tuple(str(p.resolve()) for p in manifest_paths if p)
    mtimes: list[str] = []
    for p in manifest_paths:
        if p.is_file():
            try:
                mtimes.append(f"{p}:{p.stat().st_mtime_ns}")
            except OSError:
                mtimes.append(f"{p}:missing")
        else:
            mtimes.append(f"{p}:missing")
    sig = tuple(paths_norm) + tuple(mtimes)
    if _cache_map is None or _cache_key != sig:
        _cache_map = _load_maps(root, list(manifest_paths))
        _cache_key = sig
    key = str(feature_resolved.resolve()).replace("\\", "/").lower()
    return _cache_map.get(key)


def default_manifest_paths(root: Path) -> list[Path]:
    return [
        root / "data/processed_asr_ocr_full/manifest_deduped.jsonl",
        root / "data/processed_asr_ocr_full/manifest.jsonl",
        root / "data/processed_asr_dedup/manifest_clean.jsonl",
    ]


def parse_manifest_path_list(root: Path, raw: str) -> list[Path]:
    if not (raw or "").strip():
        return default_manifest_paths(root)
    out: list[Path] = []
    for part in raw.replace(";", "\n").split("\n"):
        p = part.strip()
        if not p:
            continue
        q = Path(p)
        if not q.is_absolute():
            q = (root / q).resolve()
        out.append(q)
    return out if out else default_manifest_paths(root)
