from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

from preprocessing.labels import load_label_config, path_to_unified_id, raw_alias_to_id


VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


def _norm_rel(path_like: str | Path) -> str:
    return str(path_like).replace("\\", "/").lstrip("./")


def _iter_videos(video_root: Path):
    for p in video_root.rglob("*"):
        if p.is_file() and p.suffix.lower() in VIDEO_EXTS:
            yield p


def _load_gold_map(gold_csv: Path, cfg: dict[str, Any], video_root: Path) -> dict[str, tuple[int, str]]:
    """
    gold csv 支持列（任选其一）：
    - rel_path / video_path
    - label_id 或 raw_label / label / category
    """
    out: dict[str, tuple[int, str]] = {}
    id_to_name = {
        int(c["id"]): str(c["name"])
        for c in cfg.get("unified_classes", [])
        if isinstance(c, dict) and "id" in c and "name" in c
    }

    with gold_csv.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rel_raw = (row.get("rel_path") or "").strip()
            vp_raw = (row.get("video_path") or "").strip()
            if not rel_raw and not vp_raw:
                continue

            if rel_raw:
                rel = _norm_rel(rel_raw)
            else:
                vp = Path(vp_raw)
                if vp.is_absolute():
                    try:
                        rel = _norm_rel(vp.resolve().relative_to(video_root.resolve()))
                    except ValueError:
                        continue
                else:
                    rel = _norm_rel(vp)

            label_id_s = (row.get("label_id") or "").strip()
            raw_s = (row.get("raw_label") or row.get("label") or row.get("category") or "").strip()
            label_id: int | None = None

            if label_id_s:
                try:
                    label_id = int(label_id_s)
                except ValueError:
                    label_id = None
            if label_id is None and raw_s:
                label_id = raw_alias_to_id(raw_s, cfg)

            if label_id is None:
                continue
            label_name = id_to_name.get(int(label_id), "safe")
            out[rel] = (int(label_id), label_name)
    return out


def _read_existing_manifest(path: Path) -> dict[str, dict[str, Any]]:
    by_rel: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except json.JSONDecodeError:
                continue
            rel = obj.get("rel_path")
            if isinstance(rel, str) and rel:
                by_rel[_norm_rel(rel)] = obj
    return by_rel


def main() -> None:
    ap = argparse.ArgumentParser(description="生成带 label_source 的 manifest_v2（gold/weak）")
    ap.add_argument("--video-root", type=Path, default=Path("video"))
    ap.add_argument("--label-config", type=Path, default=Path("preprocessing/config/label_mapping.yaml"))
    ap.add_argument("--gold-csv", type=Path, default=None, help="可选：人工/官方标签 CSV")
    ap.add_argument("--existing-manifest", type=Path, default=None, help="可选：已有 manifest，保留其额外字段（如 feature_pt）")
    ap.add_argument("--out-manifest", type=Path, default=Path("data/manifest_v2.jsonl"))
    ap.add_argument("--stats-json", type=Path, default=Path("data/manifest_v2_stats.json"))
    args = ap.parse_args()

    video_root = args.video_root.resolve()
    cfg = load_label_config(args.label_config.resolve())
    gold_map = _load_gold_map(args.gold_csv.resolve(), cfg, video_root) if args.gold_csv else {}
    existing = _read_existing_manifest(args.existing_manifest.resolve()) if args.existing_manifest else {}

    args.out_manifest.parent.mkdir(parents=True, exist_ok=True)
    args.stats_json.parent.mkdir(parents=True, exist_ok=True)

    items: list[dict[str, Any]] = []
    source_counter = Counter()
    label_counter = Counter()
    override_counter = 0

    for vp in _iter_videos(video_root):
        rel = _norm_rel(vp.resolve().relative_to(video_root))
        weak_id, weak_name = path_to_unified_id(vp, video_root, cfg)
        rec: dict[str, Any] = {
            "rel_path": rel,
            "video_path": str(vp.resolve()).replace("\\", "/"),
            "label_id": int(weak_id),
            "label_name": weak_name,
            "label_source": "weak",
        }

        if rel in existing:
            # 保留既有字段（feature_pt/video_id 等），但以下字段以当前逻辑为准。
            old = dict(existing[rel])
            old.update(rec)
            rec = old

        if rel in gold_map:
            gid, gname = gold_map[rel]
            if int(weak_id) != int(gid):
                override_counter += 1
            rec["label_id"] = int(gid)
            rec["label_name"] = gname
            rec["label_source"] = "gold"

        source_counter[rec["label_source"]] += 1
        label_counter[int(rec["label_id"])] += 1
        items.append(rec)

    items.sort(key=lambda x: x["rel_path"])
    with args.out_manifest.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")

    stats = {
        "video_root": str(video_root).replace("\\", "/"),
        "out_manifest": str(args.out_manifest.resolve()).replace("\\", "/"),
        "total": len(items),
        "source_count": dict(source_counter),
        "label_count_by_id": dict(sorted(label_counter.items(), key=lambda kv: kv[0])),
        "gold_overrides_weak": override_counter,
    }
    args.stats_json.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"saved: {args.out_manifest}")
    print(f"stats: {args.stats_json}")
    print(json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    main()
