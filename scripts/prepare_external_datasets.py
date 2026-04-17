from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from preprocessing.labels import load_label_config, path_to_unified_id, raw_alias_to_id


VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


def _norm_rel(path_like: str | Path) -> str:
    return str(path_like).replace("\\", "/").lstrip("./")


def _iter_videos(root: Path):
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in VIDEO_EXTS:
            yield p


def _load_labels_from_csv(csv_path: Path, cfg: dict[str, Any], dataset_root: Path) -> dict[str, tuple[int, str]]:
    out: dict[str, tuple[int, str]] = {}
    id_to_name = {
        int(c["id"]): str(c["name"])
        for c in cfg.get("unified_classes", [])
        if isinstance(c, dict) and "id" in c and "name" in c
    }
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rel_raw = (row.get("rel_path") or "").strip()
            vp_raw = (row.get("video_path") or row.get("file") or row.get("path") or "").strip()
            if not rel_raw and not vp_raw:
                continue

            if rel_raw:
                rel = _norm_rel(rel_raw)
            else:
                vp = Path(vp_raw)
                if vp.is_absolute():
                    try:
                        rel = _norm_rel(vp.resolve().relative_to(dataset_root.resolve()))
                    except ValueError:
                        continue
                else:
                    rel = _norm_rel(vp)

            lid_s = (row.get("label_id") or "").strip()
            raw_s = (row.get("raw_label") or row.get("label") or row.get("category") or "").strip()
            lid: int | None = None
            if lid_s:
                try:
                    lid = int(lid_s)
                except ValueError:
                    lid = None
            if lid is None and raw_s:
                lid = raw_alias_to_id(raw_s, cfg)
            if lid is None:
                continue

            out[rel] = (int(lid), id_to_name.get(int(lid), "safe"))
    return out


def _scan_one_dataset(ds_root: Path, cfg: dict[str, Any], dataset_name: str) -> list[dict[str, Any]]:
    label_csv = ds_root / "labels.csv"
    gold_map = _load_labels_from_csv(label_csv, cfg, ds_root) if label_csv.is_file() else {}
    rows: list[dict[str, Any]] = []

    for vp in _iter_videos(ds_root):
        rel = _norm_rel(vp.resolve().relative_to(ds_root.resolve()))
        if rel in gold_map:
            lid, lname = gold_map[rel]
            source = "gold"
        else:
            lid, lname = path_to_unified_id(vp, ds_root, cfg)
            source = "weak"
        rows.append(
            {
                "dataset": dataset_name,
                "dataset_root": str(ds_root.resolve()).replace("\\", "/"),
                "rel_path": rel,
                "video_path": str(vp.resolve()).replace("\\", "/"),
                "label_id": int(lid),
                "label_name": lname,
                "label_source": source,
            }
        )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="将外部视频数据集统一转换为训练索引（含 label_source）")
    ap.add_argument("--external-root", type=Path, default=Path("data/external_raw"))
    ap.add_argument("--label-config", type=Path, default=Path("preprocessing/config/label_mapping.yaml"))
    ap.add_argument("--out-jsonl", type=Path, default=Path("data/external_prepared/samples.jsonl"))
    ap.add_argument("--stats-json", type=Path, default=Path("data/external_prepared/stats.json"))
    ap.add_argument(
        "--datasets",
        type=str,
        default="",
        help="逗号分隔的数据集目录名（空则扫描 external-root 下所有一级目录）",
    )
    args = ap.parse_args()

    root = args.external_root.resolve()
    cfg = load_label_config(args.label_config.resolve())
    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    args.stats_json.parent.mkdir(parents=True, exist_ok=True)

    if args.datasets.strip():
        ds_names = [x.strip() for x in args.datasets.split(",") if x.strip()]
        ds_dirs = [root / n for n in ds_names if (root / n).is_dir()]
    else:
        ds_dirs = [p for p in root.iterdir() if p.is_dir()] if root.is_dir() else []

    all_rows: list[dict[str, Any]] = []
    ds_counter = Counter()
    src_counter = Counter()
    label_counter = Counter()

    for ds in ds_dirs:
        rows = _scan_one_dataset(ds, cfg, ds.name)
        all_rows.extend(rows)
        ds_counter[ds.name] += len(rows)
        for r in rows:
            src_counter[r["label_source"]] += 1
            label_counter[int(r["label_id"])] += 1

    all_rows.sort(key=lambda x: (x["dataset"], x["rel_path"]))
    with args.out_jsonl.open("w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    stats = {
        "external_root": str(root).replace("\\", "/"),
        "datasets_scanned": [p.name for p in ds_dirs],
        "total_samples": len(all_rows),
        "samples_by_dataset": dict(ds_counter),
        "samples_by_source": dict(src_counter),
        "samples_by_label_id": dict(sorted(label_counter.items(), key=lambda kv: kv[0])),
        "out_jsonl": str(args.out_jsonl.resolve()).replace("\\", "/"),
    }
    args.stats_json.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"saved: {args.out_jsonl}")
    print(f"stats: {args.stats_json}")
    print(json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    main()
