from __future__ import annotations

import argparse
import json
from pathlib import Path


def _load_clean_manifest(path: Path) -> dict[str, dict]:
    by_rel: dict[str, dict] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            obj = json.loads(s)
            rel = obj.get("rel_path")
            if isinstance(rel, str) and rel:
                by_rel[rel] = obj
    return by_rel


def _write_jsonl(path: Path, items: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description="根据 train_val_test_split.json 导出 train/val/test.jsonl")
    ap.add_argument("--clean-manifest", type=Path, default=Path("data/processed_asr_ocr_full/manifest_clean.jsonl"))
    ap.add_argument("--split-file", type=Path, default=Path("data/processed_asr_ocr_full/train_val_test_split.json"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/processed_asr_ocr_full"))
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    by_rel = _load_clean_manifest(args.clean_manifest)
    splits = json.loads(args.split_file.read_text(encoding="utf-8"))

    for split_name in ("train", "val", "test"):
        rels = splits.get(split_name, [])
        rows = [by_rel[r] for r in rels if r in by_rel]
        out = args.out_dir / f"{split_name}.jsonl"
        _write_jsonl(out, rows)
        print(f"{split_name}: {len(rows)} -> {out}")


if __name__ == "__main__":
    main()

