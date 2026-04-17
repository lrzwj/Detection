"""
AM3 向 v0：在已对齐的 512×3 特征上训练。

- 非对称融合：先融合文本+音频支路，再与「图像枢轴」门控融合（可写进架构图「非对称」）。
- 跨模态对比：对编码后的模态向量做 InfoNCE（batch 内负样本），与分类 CE 加权相加。

用法见 main()；数据格式与 baseline_train 相同（jsonl + feature_pt .pt）。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


class TripletFeatureDataset(Dataset):
    def __init__(self, jsonl_path: Path):
        self.rows: list[dict] = []
        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                self.rows.append(json.loads(s))

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        data = torch.load(row["feature_pt"], map_location="cpu", weights_only=False)
        t = data["text"].float()
        i = data["image"].float()
        a = data["audio"].float()
        y = int(row["label_id"])
        return t, i, a, y


class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, weight: torch.Tensor | None = None):
        super().__init__()
        self.gamma = gamma
        self.ce = nn.CrossEntropyLoss(weight=weight, reduction="none")

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ce_loss = self.ce(logits, target)
        pt = torch.exp(-ce_loss)
        return (((1 - pt) ** self.gamma) * ce_loss).mean()


class AM3LiteFusion(nn.Module):
    """每模态编码 → TA 支路 → 与图像枢轴门控融合 → 分类。"""

    def __init__(self, in_dim: int = 512, hidden: int = 256, n_classes: int = 5, proj_dim: int = 128):
        super().__init__()
        self.hidden = hidden
        self.proj_dim = proj_dim
        self.enc_t = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(inplace=True), nn.Linear(hidden, hidden))
        self.enc_i = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(inplace=True), nn.Linear(hidden, hidden))
        self.enc_a = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(inplace=True), nn.Linear(hidden, hidden))
        self.ta_merge = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.ReLU(inplace=True), nn.Linear(hidden, hidden))
        self.gate = nn.Sequential(nn.Linear(hidden, hidden), nn.Sigmoid())
        self.head = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(hidden, n_classes),
        )
        self.proj_t = nn.Linear(hidden, proj_dim)
        self.proj_i = nn.Linear(hidden, proj_dim)
        self.proj_a = nn.Linear(hidden, proj_dim)

    def encode(self, t: torch.Tensor, i: torch.Tensor, a: torch.Tensor) -> tuple[torch.Tensor, ...]:
        ht, hi, ha = self.enc_t(t), self.enc_i(i), self.enc_a(a)
        ta = self.ta_merge(torch.cat([ht, ha], dim=-1))
        g = self.gate(hi)
        fused = g * ta + (1.0 - g) * hi
        h = torch.cat([hi, fused], dim=-1)
        return ht, hi, ha, ta, h

    def forward_logits(self, t: torch.Tensor, i: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        *_, h = self.encode(t, i, a)
        return self.head(h)

    def forward_proj(self, ht: torch.Tensor, hi: torch.Tensor, ha: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        zt = F.normalize(self.proj_t(ht), dim=-1)
        zi = F.normalize(self.proj_i(hi), dim=-1)
        za = F.normalize(self.proj_a(ha), dim=-1)
        return zt, zi, za


def _infer_num_classes(train_jsonl: Path) -> int:
    labels: set[int] = set()
    with train_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            labels.add(int(json.loads(s)["label_id"]))
    return max(labels) + 1 if labels else 1


def _compute_class_weights(train_ds: TripletFeatureDataset, n_classes: int) -> torch.Tensor:
    counts = torch.zeros(n_classes, dtype=torch.float32)
    for row in train_ds.rows:
        counts[int(row["label_id"])] += 1.0
    counts = torch.clamp(counts, min=1.0)
    return counts.sum() / (counts * n_classes)


def _info_nce(x: torch.Tensor, y: torch.Tensor, temperature: float) -> torch.Tensor:
    """对称 InfoNCE，x,y 已 L2 归一化。"""
    logits = (x @ y.T) / temperature
    targets = torch.arange(x.size(0), device=x.device, dtype=torch.long)
    return 0.5 * (F.cross_entropy(logits, targets) + F.cross_entropy(logits.T, targets))


def _cross_modal_contrastive(zt: torch.Tensor, zi: torch.Tensor, za: torch.Tensor, temperature: float) -> torch.Tensor:
    return (_info_nce(zt, zi, temperature) + _info_nce(zt, za, temperature) + _info_nce(zi, za, temperature)) / 3.0


def _evaluate(model: AM3LiteFusion, loader: DataLoader, device: torch.device, n_classes: int):
    model.eval()
    total = correct = 0
    pred_by_cls = [0] * n_classes
    hit_by_cls = [0] * n_classes
    true_by_cls = [0] * n_classes
    conf = [[0] * n_classes for _ in range(n_classes)]
    with torch.inference_mode():
        for t, i, a, y in loader:
            t = t.to(device)
            i = i.to(device)
            a = a.to(device)
            y = y.to(device)
            logits = model.forward_logits(t, i, a)
            pred = logits.argmax(dim=1)
            total += y.numel()
            correct += (pred == y).sum().item()
            for pi, yi in zip(pred.tolist(), y.tolist()):
                pred_by_cls[pi] += 1
                true_by_cls[yi] += 1
                conf[yi][pi] += 1
                if pi == yi:
                    hit_by_cls[yi] += 1
    acc = correct / total if total > 0 else 0.0
    recall_macro = 0.0
    per_class: dict = {}
    valid_cls = 0
    for c in range(n_classes):
        tp = hit_by_cls[c]
        p = pred_by_cls[c]
        t = true_by_cls[c]
        precision = tp / p if p > 0 else 0.0
        recall = tp / t if t > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        per_class[str(c)] = {"precision": precision, "recall": recall, "f1": f1, "support": t}
        if t > 0:
            recall_macro += recall
            valid_cls += 1
    recall_macro /= max(valid_cls, 1)
    return {"acc": acc, "recall_macro": recall_macro, "per_class": per_class, "confusion_matrix": conf}


def train_loop(args: argparse.Namespace) -> None:
    device = torch.device(args.device)
    train_ds = TripletFeatureDataset(args.train_jsonl)
    val_ds = TripletFeatureDataset(args.val_jsonl)
    test_ds = TripletFeatureDataset(args.test_jsonl)

    n_classes = _infer_num_classes(args.train_jsonl)
    model = AM3LiteFusion(hidden=args.hidden, n_classes=n_classes, proj_dim=args.proj_dim).to(device)
    if args.init_ckpt:
        init_path = Path(args.init_ckpt)
        if init_path.is_file():
            state = torch.load(init_path, map_location=device)
            model.load_state_dict(state, strict=False)
            print(f"loaded init ckpt: {init_path}")
        else:
            print(f"[warn] init ckpt not found, skip: {init_path}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    class_weights = _compute_class_weights(train_ds, n_classes).to(device) if args.use_class_weight else None
    if args.loss == "ce":
        crit_cls = nn.CrossEntropyLoss(weight=class_weights)
    else:
        crit_cls = FocalLoss(gamma=args.focal_gamma, weight=class_weights)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    best_val = -1.0
    best_path = args.out_dir / "am3_best.pt"

    for ep in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        n = 0
        for t, i, a, y in train_loader:
            t = t.to(device)
            i = i.to(device)
            a = a.to(device)
            y = y.to(device)
            logits = model.forward_logits(t, i, a)
            loss_cls = crit_cls(logits, y)
            if args.contrastive_weight > 0 and t.size(0) > 1:
                ht, hi, ha, _, _ = model.encode(t, i, a)
                zt, zi, za = model.forward_proj(ht, hi, ha)
                loss_ctr = _cross_modal_contrastive(zt, zi, za, args.temperature)
                loss = loss_cls + args.contrastive_weight * loss_ctr
            else:
                loss = loss_cls

            opt.zero_grad()
            loss.backward()
            opt.step()
            running += loss.item() * y.size(0)
            n += y.size(0)

        train_loss = running / max(n, 1)
        val_m = _evaluate(model, val_loader, device, n_classes)
        print(
            f"epoch {ep:02d} | train_loss={train_loss:.4f} | "
            f"val_acc={val_m['acc']:.4f} | val_recall_macro={val_m['recall_macro']:.4f}"
        )
        if val_m["acc"] > best_val:
            best_val = val_m["acc"]
            torch.save(model.state_dict(), best_path)

    model.load_state_dict(torch.load(best_path, map_location=device))
    test_m = _evaluate(model, test_loader, device, n_classes)
    report = {
        "model": "AM3LiteFusion",
        "best_val_acc": best_val,
        "test_acc": test_m["acc"],
        "test_recall_macro": test_m["recall_macro"],
        "test_per_class": test_m["per_class"],
        "test_confusion_matrix": test_m["confusion_matrix"],
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "hidden": args.hidden,
        "proj_dim": args.proj_dim,
        "loss": args.loss,
        "focal_gamma": args.focal_gamma,
        "use_class_weight": args.use_class_weight,
        "contrastive_weight": args.contrastive_weight,
        "temperature": args.temperature,
        "class_weights": class_weights.cpu().tolist() if class_weights is not None else None,
    }
    report_path = args.out_dir / "am3_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved model: {best_path}")
    print(f"saved report: {report_path}")
    print(json.dumps(report, ensure_ascii=False))


def main():
    root = Path(".")
    ap = argparse.ArgumentParser(description="AM3 v0：非对称融合 + 跨模态对比损失")
    ap.add_argument("--train-jsonl", type=Path, default=root / "data/processed_asr_dedup/train.jsonl")
    ap.add_argument("--val-jsonl", type=Path, default=root / "data/processed_asr_dedup/val.jsonl")
    ap.add_argument("--test-jsonl", type=Path, default=root / "data/processed_asr_dedup/test.jsonl")
    ap.add_argument("--out-dir", type=Path, default=root / "data/processed_asr_dedup/am3_v0")
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--proj-dim", type=int, default=128)
    ap.add_argument("--contrastive-weight", type=float, default=0.2, help="跨模态 InfoNCE 权重，0 关闭")
    ap.add_argument("--temperature", type=float, default=0.07)
    ap.add_argument("--loss", type=str, default="ce", choices=["ce", "focal"])
    ap.add_argument("--focal-gamma", type=float, default=2.0)
    ap.add_argument("--use-class-weight", action="store_true")
    ap.add_argument("--init-ckpt", type=Path, default=None, help="可选：从已有权重继续训练/微调")
    args = ap.parse_args()
    train_loop(args)


if __name__ == "__main__":
    main()
