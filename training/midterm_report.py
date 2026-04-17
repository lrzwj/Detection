from __future__ import annotations

import argparse
import json
from pathlib import Path


def _load_report(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _fmt(x: float) -> str:
    return f"{x:.4f}"


def build_markdown(rows: list[dict]) -> str:
    lines = []
    lines.append("# 中期检查实验小结（Baseline）")
    lines.append("")
    lines.append("## 对比结果")
    lines.append("")
    lines.append("| 实验 | test_acc | test_recall_macro | best_val_acc | loss | class_weight |")
    lines.append("|---|---:|---:|---:|---|---|")
    for r in rows:
        lines.append(
            f"| {r['name']} | {_fmt(r['test_acc'])} | {_fmt(r['test_recall_macro'])} | "
            f"{_fmt(r['best_val_acc'])} | {r.get('loss', 'ce')} | {r.get('use_class_weight', False)} |"
        )
    lines.append("")
    best_acc = max(rows, key=lambda x: x["test_acc"])
    best_recall = max(rows, key=lambda x: x["test_recall_macro"])
    lines.append("## 结论")
    lines.append("")
    lines.append(
        f"- **精度最佳**：`{best_acc['name']}`，test_acc={_fmt(best_acc['test_acc'])}。"
    )
    lines.append(
        f"- **宏召回最佳**：`{best_recall['name']}`，test_recall_macro={_fmt(best_recall['test_recall_macro'])}。"
    )
    lines.append("- 当前数据类别不平衡明显，若以安全审核漏检风险为核心，优先参考 `macro recall`。")
    lines.append("")
    lines.append("## 下一步建议")
    lines.append("")
    lines.append("- 补充 ASR/OCR 真文本链路，替代空文本占位。")
    lines.append("- 在融合头上尝试温度缩放与阈值后处理，平衡 precision/recall。")
    lines.append("- 增加 F1-macro、AUC、分层混淆矩阵作为中期检查附图。")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="汇总多组 baseline_report.json 生成中期检查 markdown")
    ap.add_argument("--inputs", type=Path, nargs="+", required=True, help="多个 report json 文件")
    ap.add_argument("--names", type=str, nargs="+", required=True, help="与 inputs 对应的实验名")
    ap.add_argument("--out", type=Path, default=Path("data/processed_asr_ocr_full/baseline/midterm_summary.md"))
    args = ap.parse_args()

    if len(args.inputs) != len(args.names):
        raise ValueError("--inputs 与 --names 数量必须一致")

    rows = []
    for name, p in zip(args.names, args.inputs):
        r = _load_report(p)
        r["name"] = name
        rows.append(r)

    md = build_markdown(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(md, encoding="utf-8")
    print(f"saved: {args.out}")


if __name__ == "__main__":
    main()

