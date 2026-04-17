from __future__ import annotations

import csv
import shutil
import subprocess
from pathlib import Path

import requests


def _run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True)


def _copy_airtlab(repo_dir: Path, video_root: Path) -> tuple[int, int]:
    src = repo_dir / "violence-detection-dataset"
    dst_nv = video_root / "NonViolence" / "AIRTLab"
    dst_v = video_root / "Violence" / "AIRTLab"
    (dst_nv / "cam1").mkdir(parents=True, exist_ok=True)
    (dst_nv / "cam2").mkdir(parents=True, exist_ok=True)
    (dst_v / "cam1").mkdir(parents=True, exist_ok=True)
    (dst_v / "cam2").mkdir(parents=True, exist_ok=True)

    n_nv = n_v = 0
    for cam in ("cam1", "cam2"):
        for p in (src / "non-violent" / cam).glob("*.mp4"):
            shutil.copy2(p, dst_nv / cam / p.name)
            n_nv += 1
        for p in (src / "violent" / cam).glob("*.mp4"):
            shutil.copy2(p, dst_v / cam / p.name)
            n_v += 1

    label_dir = video_root / "_labels"
    label_dir.mkdir(parents=True, exist_ok=True)
    for p in src.glob("*.csv"):
        shutil.copy2(p, label_dir / f"AIRTLab_{p.name}")
    return n_nv, n_v


def _download_vidharm_demo(video_root: Path) -> int:
    urls = [
        "https://user-images.githubusercontent.com/22053118/166918025-d3441a5f-143e-4181-b56b-1346fc0f6a3e.mp4",
        "https://user-images.githubusercontent.com/22053118/166918064-d80a62cf-109b-42d3-9078-47a992d0f003.mp4",
        "https://user-images.githubusercontent.com/22053118/166918176-eb6f9a86-7ac5-4c1b-86e6-b006ea21b796.mp4",
    ]
    out = video_root / "Harmful Content" / "VidHarmDemo"
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for i, u in enumerate(urls, 1):
        p = out / f"vidharm_demo_{i}.mp4"
        r = requests.get(u, timeout=60)
        r.raise_for_status()
        p.write_bytes(r.content)
        n += 1
    return n


def _write_download_report(video_root: Path, rows: list[dict]) -> Path:
    out = video_root / "_labels" / "download_report.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["dataset", "target_dir", "count", "label_strategy", "notes"],
        )
        w.writeheader()
        w.writerows(rows)
    return out


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    video_root = root / "video"
    external_root = root / "data" / "external_raw"
    external_root.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []

    airtlab_repo = external_root / "airtlab_violence"
    if not airtlab_repo.is_dir():
        _run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "https://github.com/airtlab/A-Dataset-for-Automatic-Violence-Detection-in-Videos.git",
                str(airtlab_repo),
            ]
        )
    n_nv, n_v = _copy_airtlab(airtlab_repo, video_root)
    rows.append(
        {
            "dataset": "AIRTLab Violence Dataset",
            "target_dir": "video/NonViolence/AIRTLab + video/Violence/AIRTLab",
            "count": n_nv + n_v,
            "label_strategy": "gold(official folder labels)",
            "notes": "non-violent->0, violent->1",
        }
    )

    n_demo = _download_vidharm_demo(video_root)
    rows.append(
        {
            "dataset": "VidHarm demo clips",
            "target_dir": "video/Harmful Content/VidHarmDemo",
            "count": n_demo,
            "label_strategy": "weak(path rule)",
            "notes": "public README demo videos",
        }
    )

    report = _write_download_report(video_root, rows)
    print(f"saved report: {report}")
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
