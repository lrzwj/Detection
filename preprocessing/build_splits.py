from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path


def _read_manifest(manifest_path: Path) -> tuple[dict[str, dict], int]:
    """
    读取原始 manifest，保留每个 rel_path 最后一条成功记录。
    返回: (clean_records_by_rel_path, error_lines)
    """
    by_rel: dict[str, dict] = {}
    error_lines = 0
    with manifest_path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except json.JSONDecodeError:
                error_lines += 1
                continue
            if "error" in obj:
                error_lines += 1
                continue
            rel = obj.get("rel_path")
            feat = obj.get("feature_pt")
            if not isinstance(rel, str) or not rel:
                continue
            if not isinstance(feat, str) or not feat:
                continue
            by_rel[rel] = obj
    return by_rel, error_lines


def _stratified_split(
    records: list[dict],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> dict[str, list[str]]:
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-8:
        raise ValueError("train/val/test 比例之和必须为 1.0")

    rng = random.Random(seed)
    grouped: dict[int, list[str]] = defaultdict(list)
    for r in records:
        label_id = int(r["label_id"])
        grouped[label_id].append(r["rel_path"])

    train, val, test = [], [], []
    for _, rels in grouped.items():
        rng.shuffle(rels)
        n = len(rels)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)
        n_test = n - n_train - n_val

        # 小类保护：优先保证 val/test 至少有样本（当 n>=3）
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

        train.extend(rels[:n_train])
        val.extend(rels[n_train : n_train + n_val])
        test.extend(rels[n_train + n_val : n_train + n_val + n_test])

    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    return {"train": train, "val": val, "test": test}


def main():
    ap = argparse.ArgumentParser(description="生成 clean manifest 与分层 train/val/test 划分")
    ap.add_argument("--manifest", type=Path, default=Path("data/processed_asr_ocr_full/manifest.jsonl"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/processed_asr_ocr_full"))
    ap.add_argument("--train", type=float, default=0.8)
    ap.add_argument("--val", type=float, default=0.1)
    ap.add_argument("--test", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    by_rel, error_lines = _read_manifest(args.manifest)
    clean_records = list(by_rel.values())
    clean_records.sort(key=lambda x: x["rel_path"])

    clean_manifest = args.out_dir / "manifest_clean.jsonl"
    with clean_manifest.open("w", encoding="utf-8") as f:
        for rec in clean_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    splits = _stratified_split(clean_records, args.train, args.val, args.test, args.seed)
    split_path = args.out_dir / "train_val_test_split.json"
    with split_path.open("w", encoding="utf-8") as f:
        json.dump(splits, f, ensure_ascii=False, indent=2)

    # 统计
    label_counter = Counter(int(r["label_id"]) for r in clean_records)
    stats = {
        "source_manifest": str(args.manifest).replace("\\", "/"),
        "clean_manifest": str(clean_manifest).replace("\\", "/"),
        "split_file": str(split_path).replace("\\", "/"),
        "all_clean_records": len(clean_records),
        "error_lines_in_source_manifest": error_lines,
        "class_count_by_label_id": dict(sorted(label_counter.items(), key=lambda x: x[0])),
        "split_sizes": {k: len(v) for k, v in splits.items()},
        "ratios": {"train": args.train, "val": args.val, "test": args.test},
        "seed": args.seed,
    }
    stats_path = args.out_dir / "dataset_stats.json"
    with stats_path.open("w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print(f"clean manifest: {clean_manifest}")
    print(f"split file: {split_path}")
    print(f"stats file: {stats_path}")
    print(f"clean samples: {len(clean_records)}")


if __name__ == "__main__":
    main()

