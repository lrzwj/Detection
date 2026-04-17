from __future__ import annotations

import argparse
import csv
from pathlib import Path


VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


LABEL_ID_BY_TOP = {
    "Safe": 0,
    "NonViolence": 0,
    "Violence": 1,
    "Adult Content": 2,
    "Harmful Content": 3,
    "Suicide": 4,
}


def _norm_rel(p: Path) -> str:
    return str(p).replace("\\", "/").lstrip("./")


def main() -> None:
    ap = argparse.ArgumentParser(description="按 TikHarm+RLVS 官方目录结构生成 gold 标签 CSV")
    ap.add_argument("--video-root", type=Path, default=Path("video"))
    ap.add_argument("--out-csv", type=Path, default=Path("data/labeling/gold_labels_official_auto.csv"))
    args = ap.parse_args()

    video_root = args.video_root.resolve()
    rows: list[dict[str, str | int]] = []

    # 非官方补充数据（保持 weak）：我们自动下载/新增的样例目录
    exclude_prefixes = {
        "Safe/PublicSamples/",
        "Harmful Content/VidHarmDemo/",
        "Harmful Content/VidHarmClipSource/",
        "NonViolence/AIRTLab/",
        "Violence/AIRTLab/",
    }

    for p in video_root.rglob("*"):
        if not p.is_file() or p.suffix.lower() not in VIDEO_EXTS:
            continue
        rel = _norm_rel(p.relative_to(video_root))
        parts = rel.split("/")
        if not parts:
            continue
        top = parts[0]
        if top not in LABEL_ID_BY_TOP:
            continue
        if any(rel.startswith(pref) for pref in exclude_prefixes):
            continue
        rows.append(
            {
                "rel_path": rel,
                "label_id": int(LABEL_ID_BY_TOP[top]),
                "raw_label": top,
                "notes": "official_structure_auto",
            }
        )

    rows.sort(key=lambda x: str(x["rel_path"]))
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_csv.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["rel_path", "label_id", "raw_label", "notes"])
        w.writeheader()
        w.writerows(rows)

    print(f"saved: {args.out_csv}")
    print(f"gold_rows: {len(rows)}")


if __name__ == "__main__":
    main()
