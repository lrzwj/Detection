from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml


def load_label_config(config_path: Path | str) -> dict[str, Any]:
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def path_to_unified_id(video_path: Path, root: Path, cfg: dict[str, Any]) -> tuple[int, str]:
    """根据路径规则解析统一标签 id 与类别英文名。"""
    try:
        rel = video_path.resolve().relative_to(root.resolve())
    except ValueError:
        rel = video_path

    parts = list(rel.parts)
    unified_id: int | None = None

    for rule in cfg.get("path_rules", []):
        segs = rule.get("segments") or []
        if all(s in parts for s in segs):
            unified_id = int(rule["unified_id"])
            break

    if unified_id is None:
        unified_id = int(cfg.get("default_unified_id", 0))

    id_to_name = {
        c["id"]: c["name"]
        for c in cfg.get("unified_classes", [])
        if isinstance(c, dict) and "id" in c and "name" in c
    }
    name = id_to_name.get(unified_id, "safe")
    return unified_id, name


def raw_alias_to_id(raw: str, cfg: dict[str, Any]) -> int | None:
    aliases = cfg.get("raw_label_aliases") or {}
    return aliases.get(raw.strip())
