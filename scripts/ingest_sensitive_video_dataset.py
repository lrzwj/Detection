"""
处理 video/Sensitive-Video-Dataset-main：IEEE「110K Sensitive Video」配套工具仓库。

说明：官方数据集**不提供原始 mp4**，只有 Inception+VGGish 特征（npz）与 dataset_index.csv。
本脚本在你把 IEEE DataPort 文件放进该目录（或指定 --ieee-root）后：
  - 解析 dataset_index.csv → 按 macro/micro 映射到 AM3 五类 label_id，写出 jsonl 清单；
  - 可选扫描 npz 的 key 前缀（proper_/improper_）做粗统计。

无 csv/npz 时仅写出 status.json，并提示下载方式。

用法（项目根）:
  python scripts/ingest_sensitive_video_dataset.py
  python scripts/ingest_sensitive_video_dataset.py --toolkit-root video/Sensitive-Video-Dataset-main --ieee-root video/Sensitive-Video-Dataset-main/ieee_data
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUT_DIR = ROOT / "data" / "ingested" / "sensitive_video"

# macro/micro → AM3 五类（与 label_mapping 名称一致）
def row_to_unified_id(macro: str, micro: str) -> tuple[int, str]:
    m = (macro or "").strip().lower()
    u = (micro or "").strip().lower()
    if m in ("safe", "proper"):
        return 0, "safe"
    if m in ("sensitive", "improper"):
        if u == "pornography":
            return 2, "adult_sensitive"
        if u == "gore":
            return 1, "violence"
        return 3, "harmful"
    return 3, "harmful"


def _find_dataset_index(iroot: Path) -> Path | None:
    for name in ("dataset_index.csv", "Dataset_index.csv", "dataset_index.CSV"):
        p = iroot / name
        if p.is_file():
            return p
    for p in iroot.rglob("dataset_index.csv"):
        if p.is_file():
            return p
    return None


def ingest_csv(csv_path: Path) -> list[dict]:
    rows_out: list[dict] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        sample = f.read(4096)
        f.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample)
        except csv.Error:
            dialect = csv.excel
        reader = csv.DictReader(f, dialect=dialect)
        if not reader.fieldnames:
            return rows_out
        fields = {x.lower().strip(): x for x in reader.fieldnames if x}

        def col(*candidates: str) -> str | None:
            for c in candidates:
                if c.lower() in fields:
                    return fields[c.lower()]
            return None

        c_macro = col("macroclass", "macro_class", "class")
        c_micro = col("microclass", "micro_class")
        c_id = col("id", "video_id", "videoid", "index")
        c_name = col("name", "title", "filename")
        c_fp = col("filepath", "path", "file_path")

        for i, row in enumerate(reader):
            macro = ""
            micro = ""
            if c_macro and row.get(c_macro):
                macro = str(row[c_macro])
            if c_micro and row.get(c_micro):
                micro = str(row[c_micro])
            if not macro:
                cls = (row.get(fields.get("class", ""), "") if fields.get("class") else "") or ""
                if str(cls).lower() in ("proper", "safe"):
                    macro = "safe"
                elif str(cls).lower() in ("improper", "sensitive"):
                    macro = "sensitive"
            lid, lname = row_to_unified_id(macro, micro)
            vid = ""
            if c_id and row.get(c_id):
                vid = str(row[c_id]).strip()
            elif c_name and row.get(c_name):
                vid = str(row[c_name]).strip()
            else:
                vid = f"row_{i}"
            rec = {
                "source": "ieee_sensitive_video_index",
                "video_id": vid,
                "label_id": lid,
                "label_name": lname,
                "macroclass": macro,
                "microclass": micro,
                "note": "无官方原始视频文件；若自有同源 mp4，可放入 video/0x_* 后走 preprocessing",
            }
            if c_fp and row.get(c_fp):
                rec["filepath_original"] = str(row[c_fp])[:500]
            rows_out.append(rec)
    return rows_out


def scan_npz_keys(npz_roots: list[Path]) -> list[dict]:
    try:
        import numpy as np
    except ImportError:
        return []
    out: list[dict] = []
    for nd in npz_roots:
        if not nd.is_dir():
            continue
        for npz in sorted(nd.glob("*.npz")):
            try:
                z = np.load(npz, allow_pickle=True)
                keys = list(z.files)
                z.close()
            except OSError as e:
                out.append({"npz": str(npz), "error": str(e)})
                continue
            for k in keys:
                prefix = "unknown"
                if k.startswith("proper_"):
                    prefix = "proper"
                elif k.startswith("improper_"):
                    prefix = "improper"
                lid = 0 if prefix == "proper" else 3
                out.append(
                    {
                        "source": "npz_key",
                        "npz_file": npz.name,
                        "key": k,
                        "label_id_coarse": lid,
                        "label_name_coarse": "safe" if lid == 0 else "harmful",
                    }
                )
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="ingest 110K Sensitive Video 索引/npz（无视频）")
    ap.add_argument(
        "--toolkit-root",
        type=Path,
        default=ROOT / "video" / "Sensitive-Video-Dataset-main",
        help="GitHub 工具仓库路径",
    )
    ap.add_argument(
        "--ieee-root",
        type=Path,
        default=None,
        help="IEEE 解压目录（含 dataset_index.csv / batch npz）；默认尝试 toolkit-root 与其子目录 ieee_data",
    )
    args = ap.parse_args()

    toolkit = args.toolkit_root.resolve()
    ieee_candidates = []
    if args.ieee_root is not None:
        ieee_candidates.append(args.ieee_root.resolve())
    ieee_candidates.extend(
        [
            toolkit,
            toolkit / "ieee_data",
            toolkit / "IEEE",
            toolkit / "data",
        ]
    )
    ieee_root = None
    for c in ieee_candidates:
        if c.is_dir() and _find_dataset_index(c) is not None:
            ieee_root = c
            break
    if ieee_root is None:
        for c in ieee_candidates:
            if c.is_dir() and any(c.glob("**/*.npz")):
                ieee_root = c
                break

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    status: dict = {
        "toolkit_root": str(toolkit),
        "ieee_root_searched": [str(x) for x in ieee_candidates],
        "dataset_index_found": None,
        "npz_batches": [],
    }

    idx_path = _find_dataset_index(ieee_root) if ieee_root else None
    if idx_path:
        status["dataset_index_found"] = str(idx_path)
        rows = ingest_csv(idx_path)
        outp = OUT_DIR / "from_dataset_index.jsonl"
        with outp.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        by_l = Counter(r["label_id"] for r in rows)
        status["index_rows"] = len(rows)
        status["label_id_counts"] = {str(k): v for k, v in sorted(by_l.items())}
        print(f"wrote {outp} ({len(rows)} rows)")
    else:
        print("未找到 dataset_index.csv。请将 IEEE DataPort 数据解压到 video/Sensitive-Video-Dataset-main/ieee_data/ 等路径后重试。")
        status["index_rows"] = 0

    npz_dirs = []
    if ieee_root and ieee_root.is_dir():
        for sub in (
            "train_val_batches",
            "non_sequential_train_val_batches",
        ):
            d = ieee_root / sub
            if d.is_dir():
                npz_dirs.append(d)
    if toolkit.is_dir():
        for sub in ("train_val_batches", "non_sequential_train_val_batches"):
            d = toolkit / sub
            if d.is_dir():
                npz_dirs.append(d)

    status["npz_batches"] = [str(d) for d in npz_dirs]
    if npz_dirs:
        nk = scan_npz_keys(npz_dirs)
        if nk:
            outp2 = OUT_DIR / "from_npz_keys.jsonl"
            with outp2.open("w", encoding="utf-8") as f:
                for r in nk:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            status["npz_key_rows"] = len(nk)
            print(f"wrote {outp2} ({len(nk)} key lines)")
    else:
        status["npz_key_rows"] = 0

    (OUT_DIR / "status.json").write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"status -> {OUT_DIR / 'status.json'}")


if __name__ == "__main__":
    main()
