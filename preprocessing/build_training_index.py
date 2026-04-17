from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any


def _norm_rel(s: str) -> str:
    return s.replace("\\", "/").lstrip("./")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                o = json.loads(s)
            except json.JSONDecodeError:
                continue
            if isinstance(o, dict):
                rows.append(o)
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _build_feature_map(feature_manifests: list[Path]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for mp in feature_manifests:
        for row in _read_jsonl(mp):
            rel = row.get("rel_path")
            feat = row.get("feature_pt")
            if not isinstance(rel, str) or not rel:
                continue
            if not isinstance(feat, str) or not feat:
                continue
            out[_norm_rel(rel)] = row
    return out


def _stratified_split(
    rows: list[dict[str, Any]],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-8:
        raise ValueError("train/val/test 比例之和必须为 1.0")

    rng = random.Random(seed)
    by_label: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_label[int(r["label_id"])].append(r)

    train: list[dict[str, Any]] = []
    val: list[dict[str, Any]] = []
    test: list[dict[str, Any]] = []

    for _, items in by_label.items():
        rng.shuffle(items)
        n = len(items)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)
        n_test = n - n_train - n_val
        if n >= 3:
            if n_val == 0:
                n_val = 1
                if n_train > 1:
                    n_train -= 1
            if n_test == 0:
                n_test = 1
                if n_train > 1:
                    n_train -= 1
            n_test = n - n_train - n_val

        train.extend(items[:n_train])
        val.extend(items[n_train : n_train + n_val])
        test.extend(items[n_train + n_val : n_train + n_val + n_test])

    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    return train, val, test


def main() -> None:
    ap = argparse.ArgumentParser(description="对齐 label manifest 与 feature manifest，导出 train/val/test")
    ap.add_argument("--label-manifest", type=Path, default=Path("data/manifest_v2.jsonl"))
    ap.add_argument(
        "--feature-manifests",
        type=str,
        default="data/processed_tikharm_rlvs_v1/manifest.jsonl",
        help="逗号分隔，可给多个",
    )
    ap.add_argument("--out-dir", type=Path, default=Path("data/train_ready_v1"))
    ap.add_argument("--train", type=float, default=0.8)
    ap.add_argument("--val", type=float, default=0.1)
    ap.add_argument("--test", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--weight-gold", type=float, default=1.0)
    ap.add_argument("--weight-weak", type=float, default=0.7)
    args = ap.parse_args()

    label_rows = _read_jsonl(args.label_manifest)
    feat_paths = [Path(x.strip()) for x in args.feature_manifests.split(",") if x.strip()]
    feat_map = _build_feature_map(feat_paths)

    merged: list[dict[str, Any]] = []
    missing_feature = 0
    for r in label_rows:
        rel = r.get("rel_path")
        if not isinstance(rel, str) or not rel:
            continue
        key = _norm_rel(rel)
        feat = feat_map.get(key)
        if feat is None:
            missing_feature += 1
            continue
        item = {
            "video_id": feat.get("video_id"),
            "rel_path": key,
            "feature_pt": feat.get("feature_pt"),
            "label_id": int(r["label_id"]),
            "label_name": r.get("label_name"),
            "label_source": r.get("label_source", "weak"),
            "sample_weight": args.weight_gold if r.get("label_source") == "gold" else args.weight_weak,
        }
        if not isinstance(item["feature_pt"], str) or not item["feature_pt"]:
            missing_feature += 1
            continue
        merged.append(item)

    train, val, test = _stratified_split(merged, args.train, args.val, args.test, args.seed)

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(out_dir / "manifest_train_ready.jsonl", merged)
    _write_jsonl(out_dir / "train.jsonl", train)
    _write_jsonl(out_dir / "val.jsonl", val)
    _write_jsonl(out_dir / "test.jsonl", test)

    stats: dict[str, Any] = {
        "label_manifest": str(args.label_manifest.resolve()).replace("\\", "/"),
        "feature_manifests": [str(p.resolve()).replace("\\", "/") for p in feat_paths],
        "total_label_rows": len(label_rows),
        "merged_rows": len(merged),
        "missing_feature_rows": missing_feature,
        "split_sizes": {"train": len(train), "val": len(val), "test": len(test)},
        "source_count": {
            "gold": sum(1 for x in merged if x.get("label_source") == "gold"),
            "weak": sum(1 for x in merged if x.get("label_source") != "gold"),
        },
    }
    (out_dir / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    main()
