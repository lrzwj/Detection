"""
拉取「当前环境能拿到」的公开数据并落地到本仓库约定目录。

- synthetic_safe：不依赖外网 HTTPS（OpenCV 写一段 mp4），用于打通 external_raw → 预处理。
- chineseharm：优先 git clone GitHub（多数网络下比 Python urllib 更稳）；导出合并文本 JSONL，供 ASR 侧车或文本辅助。
- hatemm：尝试 Zenodo API + 流式下载 zip；失败则打印手动链接。

用法（在项目根 e:\\Detection）:
  python scripts/prepare_public_data.py synthetic
  python scripts/prepare_public_data.py chineseharm
  python scripts/prepare_public_data.py hatemm
  python scripts/prepare_public_data.py prepare-external
  python scripts/prepare_public_data.py preprocess --device cpu
  python scripts/prepare_public_data.py all --device cpu --max-videos 50
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

EXTERNAL = ROOT / "data" / "external_raw"
PUBLIC_CORPORA = ROOT / "data" / "public_corpora"
CH_REPO = "https://github.com/zjunlp/ChineseHarm-bench.git"
ZENODO_HATEMM = "7799469"

# ChineseHarm 文本 → AM3 五类 id（训练头）；仅作文本语料/弱监督参考
CHINESEHARM_TO_UNIFIED: dict[str, int] = {
    "不违规": 0,
    "低俗色情": 2,
    "谩骂引战": 3,
    "欺诈": 3,
    "博彩": 3,
    "黑产广告": 3,
}


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def cmd_synthetic() -> None:
    import cv2
    import numpy as np

    ds = EXTERNAL / "synthetic_safe"
    clip = ds / "safe_clip"
    _ensure_dir(clip)
    mp4 = clip / "synthetic_safe.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    w, h = 320, 180
    vw = cv2.VideoWriter(str(mp4), fourcc, 6.0, (w, h))
    if not vw.isOpened():
        raise RuntimeError("VideoWriter 无法打开，请检查 OpenCV 是否支持 mp4v")
    for i in range(36):
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        frame[:] = (32, 64, 32)
        cv2.putText(frame, f"safe {i}", (12, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 1)
        vw.write(frame)
    vw.release()

    labels = ds / "labels.csv"
    with labels.open("w", encoding="utf-8-sig", newline="") as f:
        wcsv = csv.DictWriter(f, fieldnames=["rel_path", "raw_label"])
        wcsv.writeheader()
        wcsv.writerow({"rel_path": "safe_clip/synthetic_safe.mp4", "raw_label": "正常"})
    print(f"[synthetic] wrote {mp4} and {labels}")


def cmd_chineseharm() -> None:
    dest = PUBLIC_CORPORA / "ChineseHarm-bench"
    legacy = ROOT / "data" / "_tmp_ch"
    if (dest / "benchmark" / "bench.json").is_file():
        print(f"[chineseharm] already exists: {dest}")
    elif legacy.is_dir() and (legacy / "benchmark" / "bench.json").is_file():
        _ensure_dir(PUBLIC_CORPORA)
        if dest.exists():
            shutil.rmtree(dest, ignore_errors=True)
        shutil.copytree(legacy, dest)
        print(f"[chineseharm] copied legacy {legacy} -> {dest}")
    else:
        _ensure_dir(PUBLIC_CORPORA)
        if dest.exists():
            shutil.rmtree(dest, ignore_errors=True)
        r = subprocess.run(
            ["git", "clone", "--depth", "1", CH_REPO, str(dest)],
            cwd=str(PUBLIC_CORPORA),
        )
        if r.returncode != 0:
            raise SystemExit("git clone 失败，请检查网络与 git 是否可用")
        print(f"[chineseharm] cloned to {dest}")

    bench = dest / "benchmark" / "bench.json"
    rows = json.loads(bench.read_text(encoding="utf-8"))
    out_jsonl = PUBLIC_CORPORA / "chineseharm_bench_merged.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as f:
        for item in rows:
            if not isinstance(item, dict):
                continue
            zh = str(item.get("标签", "")).strip()
            text = str(item.get("文本", "")).strip()
            uid = CHINESEHARM_TO_UNIFIED.get(zh, 3)
            f.write(
                json.dumps(
                    {"source": "ChineseHarm-bench", "zh_tag": zh, "text": text, "unified_id_hint": uid},
                    ensure_ascii=False,
                )
                + "\n"
            )
    print(f"[chineseharm] merged jsonl: {out_jsonl} ({len(rows)} items)")


def _zenodo_download_record_zip(record_id: str, out_zip: Path) -> bool:
    try:
        import urllib.request
    except ImportError:
        return False
    api = f"https://zenodo.org/api/records/{record_id}"
    try:
        with urllib.request.urlopen(api, timeout=120) as resp:
            meta = json.loads(resp.read().decode())
    except OSError as e:
        print(f"[hatemm] Zenodo API 失败（可改网络或浏览器手动下载）: {e}")
        return False
    files = meta.get("files") or []
    zinfo = None
    for fi in files:
        key = str(fi.get("key", "")).lower()
        if key.endswith(".zip"):
            zinfo = fi
            break
    if zinfo is None:
        print("[hatemm] 记录中未找到 .zip 文件")
        return False
    link = zinfo.get("links", {}).get("self") or zinfo.get("links", {}).get("download")
    if not link:
        print("[hatemm] 无下载链接")
        return False
    _ensure_dir(out_zip.parent)
    print(f"[hatemm] downloading {zinfo.get('key')} …")
    try:
        urllib.request.urlretrieve(link, str(out_zip))
    except OSError as e:
        print(f"[hatemm] 下载失败: {e}\n手动: https://zenodo.org/records/{record_id}")
        return False
    return True


def cmd_hatemm() -> None:
    target = EXTERNAL / "hatemm"
    _ensure_dir(target)
    z = target / "_download.zip"
    if not _zenodo_download_record_zip(ZENODO_HATEMM, z):
        return
    with zipfile.ZipFile(z, "r") as zf:
        zf.extractall(target)
    z.unlink(missing_ok=True)
    cmd_hatemm_labels()
    print(f"[hatemm] extracted under {target}")


def cmd_hatemm_labels() -> None:
    """若已手动解压 HateMM，可单独生成 labels.csv。"""
    target = EXTERNAL / "hatemm"
    rows: list[dict[str, str]] = []
    for sub, raw in [("hate_videos", "Hate"), ("non_hate_videos", "Non Hate")]:
        d = target / sub
        if not d.is_dir():
            continue
        for vp in d.iterdir():
            if vp.suffix.lower() not in {".mp4", ".avi", ".mkv", ".webm", ".mov"}:
                continue
            rows.append({"rel_path": f"{sub}/{vp.name}", "raw_label": raw})
    if not rows:
        print(f"[hatemm-labels] 未找到视频: {target}（可先运行 hatemm 或手动解压 Zenodo）")
        return
    p = target / "labels.csv"
    with p.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["rel_path", "raw_label"])
        w.writeheader()
        w.writerows(sorted(rows, key=lambda x: x["rel_path"]))
    print(f"[hatemm-labels] wrote {p} ({len(rows)} rows)")


def cmd_prepare_external() -> None:
    script = ROOT / "scripts" / "prepare_external_datasets.py"
    argv = [
        sys.executable,
        str(script),
        "--external-root",
        str(EXTERNAL),
        "--out-jsonl",
        str(ROOT / "data" / "external_prepared" / "samples.jsonl"),
        "--stats-json",
        str(ROOT / "data" / "external_prepared" / "stats.json"),
    ]
    r = subprocess.run(argv, cwd=str(ROOT))
    if r.returncode != 0:
        raise SystemExit(r.returncode)


def cmd_preprocess(
    device: str,
    max_videos: int | None,
    encoder_ckpt: Path | None,
    *,
    only_synthetic: bool = False,
) -> None:
    out = (
        ROOT / "data" / "processed_public_synthetic"
        if only_synthetic
        else ROOT / "data" / "processed_public"
    )
    vroot = EXTERNAL / "synthetic_safe" if only_synthetic else EXTERNAL
    argv = [
        sys.executable,
        "-m",
        "preprocessing",
        "--video-root",
        str(vroot),
        "--output",
        str(out),
        "--device",
        device,
    ]
    if max_videos is not None:
        argv.extend(["--max-videos", str(max_videos)])
    if encoder_ckpt is not None:
        argv.extend(["--encoder-ckpt", str(encoder_ckpt.resolve())])
    print("run:", " ".join(argv))
    r = subprocess.run(argv, cwd=str(ROOT))
    if r.returncode != 0:
        raise SystemExit(r.returncode)
    print(f"[preprocess] manifest under {out / 'manifest.jsonl'}")


def main() -> None:
    ap = argparse.ArgumentParser(description="公开/本地可复现数据准备与预处理")
    ap.add_argument(
        "action",
        choices=["synthetic", "chineseharm", "hatemm", "hatemm-labels", "prepare-external", "preprocess", "all"],
    )
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--max-videos", type=int, default=None)
    ap.add_argument("--encoder-ckpt", type=Path, default=None, help="与已有 processed_* 目录下 preprocess_encoders.pt 对齐")
    ap.add_argument(
        "--only-synthetic",
        action="store_true",
        help="preprocess 时仅处理 external_raw/synthetic_safe（不扫同级其它数据集目录）",
    )
    ap.add_argument(
        "--preprocess-full-external",
        action="store_true",
        help="与 all 联用：预处理整个 external_raw（默认 all 只处理 synthetic 以免误扫海量视频）",
    )
    args = ap.parse_args()

    if args.action == "synthetic":
        cmd_synthetic()
    elif args.action == "chineseharm":
        cmd_chineseharm()
    elif args.action == "hatemm":
        cmd_hatemm()
    elif args.action == "hatemm-labels":
        cmd_hatemm_labels()
    elif args.action == "prepare-external":
        cmd_prepare_external()
    elif args.action == "preprocess":
        cmd_preprocess(args.device, args.max_videos, args.encoder_ckpt, only_synthetic=args.only_synthetic)
    elif args.action == "all":
        cmd_synthetic()
        try:
            cmd_chineseharm()
        except SystemExit:
            raise
        except Exception as e:
            print(f"[all] chineseharm skip: {e}")
        cmd_hatemm()
        cmd_prepare_external()
        only_syn = args.only_synthetic or not args.preprocess_full_external
        cmd_preprocess(
            args.device,
            args.max_videos,
            args.encoder_ckpt,
            only_synthetic=only_syn,
        )


if __name__ == "__main__":
    main()
