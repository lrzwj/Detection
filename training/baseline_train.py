from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


class FeatureDataset(Dataset):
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
        data = torch.load(row["feature_pt"], weights_only=False)
        x = torch.cat([data["text"], data["image"], data["audio"]], dim=0).float()  # 1536
        y = int(row["label_id"])
        return x, y


class FusionMLP(nn.Module):
    def __init__(self, in_dim: int = 1536, n_classes: int = 5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, weight: torch.Tensor | None = None):
        super().__init__()
        self.gamma = gamma
        self.ce = nn.CrossEntropyLoss(weight=weight, reduction="none")

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ce_loss = self.ce(logits, target)
        pt = torch.exp(-ce_loss)
        loss = ((1 - pt) ** self.gamma) * ce_loss
        return loss.mean()


def _infer_num_classes(train_jsonl: Path) -> int:
    labels = set()
    with train_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            labels.add(int(json.loads(s)["label_id"]))
    return max(labels) + 1 if labels else 1


def _compute_class_weights(train_ds: FeatureDataset, n_classes: int) -> torch.Tensor:
    counts = torch.zeros(n_classes, dtype=torch.float32)
    for row in train_ds.rows:
        counts[int(row["label_id"])] += 1.0
    counts = torch.clamp(counts, min=1.0)
    weights = counts.sum() / (counts * n_classes)
    return weights


def _evaluate(model: nn.Module, loader: DataLoader, device: torch.device, n_classes: int):
    model.eval()
    total = 0
    correct = 0
    pred_by_cls = [0 for _ in range(n_classes)]
    hit_by_cls = [0 for _ in range(n_classes)]
    true_by_cls = [0 for _ in range(n_classes)]
    conf = [[0 for _ in range(n_classes)] for _ in range(n_classes)]  # row=true, col=pred
    with torch.inference_mode():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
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
    per_class = {}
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


def train(args):
    device = torch.device(args.device)
    train_ds = FeatureDataset(args.train_jsonl)
    val_ds = FeatureDataset(args.val_jsonl)
    test_ds = FeatureDataset(args.test_jsonl)

    n_classes = _infer_num_classes(args.train_jsonl)
    model = FusionMLP(n_classes=n_classes).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    if args.use_class_weight:
        class_weights = _compute_class_weights(train_ds, n_classes).to(device)
    else:
        class_weights = None

    if args.loss == "ce":
        crit = nn.CrossEntropyLoss(weight=class_weights)
    elif args.loss == "focal":
        crit = FocalLoss(gamma=args.focal_gamma, weight=class_weights)
    else:
        raise ValueError(f"不支持的 loss: {args.loss}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    best_val = -1.0
    best_path = args.out_dir / "baseline_best.pt"
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for ep in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        n = 0
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            loss = crit(logits, y)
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
        "best_val_acc": best_val,
        "test_acc": test_m["acc"],
        "test_recall_macro": test_m["recall_macro"],
        "test_per_class": test_m["per_class"],
        "test_confusion_matrix": test_m["confusion_matrix"],
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "loss": args.loss,
        "focal_gamma": args.focal_gamma,
        "use_class_weight": args.use_class_weight,
        "class_weights": class_weights.cpu().tolist() if class_weights is not None else None,
    }
    report_path = args.out_dir / "baseline_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved model: {best_path}")
    print(f"saved report: {report_path}")
    print(json.dumps(report, ensure_ascii=False))


def main():
    root = Path(".")
    ap = argparse.ArgumentParser(description="三模态 512 向量拼接 baseline 训练")
    ap.add_argument("--train-jsonl", type=Path, default=root / "data/processed_asr_ocr_full/train.jsonl")
    ap.add_argument("--val-jsonl", type=Path, default=root / "data/processed_asr_ocr_full/val.jsonl")
    ap.add_argument("--test-jsonl", type=Path, default=root / "data/processed_asr_ocr_full/test.jsonl")
    ap.add_argument("--out-dir", type=Path, default=root / "data/processed_asr_ocr_full/baseline")
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--loss", type=str, default="ce", choices=["ce", "focal"])
    ap.add_argument("--focal-gamma", type=float, default=2.0)
    ap.add_argument("--use-class-weight", action="store_true", help="启用按类别频次反比加权的交叉熵")
    args = ap.parse_args()
    train(args)


if __name__ == "__main__":
    main()

