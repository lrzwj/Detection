from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path


def _first_label(v: object) -> str:
    if isinstance(v, list) and v:
        return str(v[0]).strip().lower()
    return str(v).strip().lower()


def _link_or_copy(src: Path, dst: Path) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return "exists"
    try:
        os.link(src, dst)
        return "hardlink"
    except OSError:
        pass
    try:
        os.symlink(src, dst)
        return "symlink"
    except OSError:
        pass
    import shutil

    shutil.copy2(src, dst)
    return "copy"


def main() -> None:
    ap = argparse.ArgumentParser(description="按 VidHarm 标注重排 clips 到训练目录")
    ap.add_argument("--clips-root", type=Path, default=Path("video/clips"))
    ap.add_argument("--anno-json", type=Path, default=Path("data/external_raw/vidharm_repo/refined_annotations.json"))
    ap.add_argument("--out-root", type=Path, default=Path("video/vidharm_labeled"))
    args = ap.parse_args()

    clips_root = args.clips_root.resolve()
    out_root = args.out_root.resolve()
    anno = json.loads(args.anno_json.resolve().read_text(encoding="utf-8"))

    vids = list(clips_root.rglob("*.mp4"))
    c = Counter()
    methods = Counter()
    missing: list[str] = []

    for vp in vids:
        vid = vp.stem
        meta = anno.get(vid)
        if not isinstance(meta, dict):
            missing.append(vid)
            continue
        lb = _first_label(meta.get("label"))
        # VidHarm 官方瑞典分级：BT=全年龄；7/11/15=不同强度敏感。
        if lb == "bt":
            dst = out_root / "00_safe" / vid / vp.name
            c["safe"] += 1
        elif lb in {"7", "11", "15"}:
            dst = out_root / "03_harmful" / vid / vp.name
            c[f"harmful_{lb}"] += 1
        else:
            dst = out_root / "03_harmful" / "_unknown_label" / vid / vp.name
            c["harmful_unknown"] += 1
        methods[_link_or_copy(vp, dst)] += 1

    report = {
        "clips_root": str(clips_root).replace("\\", "/"),
        "out_root": str(out_root).replace("\\", "/"),
        "total_mp4": len(vids),
        "mapped_counts": dict(c),
        "link_methods": dict(methods),
        "missing_annotation_count": len(missing),
        "missing_annotation_sample": missing[:30],
    }
    rep = out_root / "organize_report.json"
    rep.parent.mkdir(parents=True, exist_ok=True)
    rep.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))
    print(f"report: {rep}")


if __name__ == "__main__":
    main()
