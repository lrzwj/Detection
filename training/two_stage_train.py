from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def _read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            rows.append(json.loads(s))
    return rows


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _filter_by_source(rows: list[dict], source: str) -> list[dict]:
    return [r for r in rows if str(r.get("label_source", "weak")).lower() == source]


def _run(cmd: list[str]) -> None:
    print("run:", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="两阶段训练：先 weak 预训练，再用 gold 微调")
    ap.add_argument("--train-jsonl", type=Path, required=True)
    ap.add_argument("--val-jsonl", type=Path, required=True)
    ap.add_argument("--test-jsonl", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("data/train_ready_v2/two_stage"))
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--stage1-epochs", type=int, default=10)
    ap.add_argument("--stage2-epochs", type=int, default=6)
    ap.add_argument("--stage1-lr", type=float, default=1e-3)
    ap.add_argument("--stage2-lr", type=float, default=3e-4)
    args = ap.parse_args()

    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    stage_data = out / "stage_data"
    stage_data.mkdir(parents=True, exist_ok=True)

    train_rows = _read_jsonl(args.train_jsonl)
    val_rows = _read_jsonl(args.val_jsonl)
    test_rows = _read_jsonl(args.test_jsonl)

    train_weak = _filter_by_source(train_rows, "weak")
    val_weak = _filter_by_source(val_rows, "weak")
    test_weak = _filter_by_source(test_rows, "weak")
    train_gold = _filter_by_source(train_rows, "gold")
    val_gold = _filter_by_source(val_rows, "gold")
    test_gold = _filter_by_source(test_rows, "gold")

    _write_jsonl(stage_data / "train_weak.jsonl", train_weak)
    _write_jsonl(stage_data / "val_weak.jsonl", val_weak)
    _write_jsonl(stage_data / "test_weak.jsonl", test_weak)
    _write_jsonl(stage_data / "train_gold.jsonl", train_gold)
    _write_jsonl(stage_data / "val_gold.jsonl", val_gold)
    _write_jsonl(stage_data / "test_gold.jsonl", test_gold)

    stats = {
        "weak": {"train": len(train_weak), "val": len(val_weak), "test": len(test_weak)},
        "gold": {"train": len(train_gold), "val": len(val_gold), "test": len(test_gold)},
    }
    (out / "two_stage_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False))

    stage1_dir = out / "stage1_weak"
    _run(
        [
            sys.executable,
            str(Path("training/am3_train.py")),
            "--train-jsonl",
            str(stage_data / "train_weak.jsonl"),
            "--val-jsonl",
            str(stage_data / "val_weak.jsonl"),
            "--test-jsonl",
            str(stage_data / "test_weak.jsonl"),
            "--out-dir",
            str(stage1_dir),
            "--device",
            args.device,
            "--epochs",
            str(args.stage1_epochs),
            "--batch-size",
            str(args.batch_size),
            "--lr",
            str(args.stage1_lr),
            "--use-class-weight",
        ]
    )

    stage1_ckpt = stage1_dir / "am3_best.pt"
    if len(train_gold) == 0 or len(val_gold) == 0 or len(test_gold) == 0:
        print("[info] gold 数据不足，跳过 stage2 微调。")
        return

    stage2_dir = out / "stage2_gold_finetune"
    _run(
        [
            sys.executable,
            str(Path("training/am3_train.py")),
            "--train-jsonl",
            str(stage_data / "train_gold.jsonl"),
            "--val-jsonl",
            str(stage_data / "val_gold.jsonl"),
            "--test-jsonl",
            str(stage_data / "test_gold.jsonl"),
            "--out-dir",
            str(stage2_dir),
            "--device",
            args.device,
            "--epochs",
            str(args.stage2_epochs),
            "--batch-size",
            str(args.batch_size),
            "--lr",
            str(args.stage2_lr),
            "--use-class-weight",
            "--init-ckpt",
            str(stage1_ckpt),
        ]
    )


if __name__ == "__main__":
    main()
