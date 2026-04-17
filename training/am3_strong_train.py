"""
更强 AM3：三模态 token + TransformerEncoder 融合；可选拼接 BLIP sidecar 向量。

- 无 BLIP：仅 T/I/A 三个 512→d_model 的 token + 类型嵌入 + Encoder。
- 有 BLIP：`--blip-cache-dir` 指向 `cache_blip_manifest.py` 输出目录，glob 按 video_id 加载。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


class TripletDatasetStrong(Dataset):
    def __init__(self, jsonl_path: Path, blip_cache_dir: Path | None):
        self.rows: list[dict] = []
        self.blip_cache_dir = Path(blip_cache_dir).resolve() if blip_cache_dir else None
        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                self.rows.append(json.loads(s))

    def __len__(self) -> int:
        return len(self.rows)

    def _blip_for(self, vid: str) -> torch.Tensor:
        if not self.blip_cache_dir:
            return torch.zeros(256)
        p = self.blip_cache_dir / f"{vid}.pt"
        if not p.exists():
            return torch.zeros(256)
        try:
            t = torch.load(p, map_location="cpu", weights_only=True)
            if t.dim() == 1:
                return t.float()
        except Exception:
            pass
        return torch.zeros(256)

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        data = torch.load(row["feature_pt"], map_location="cpu", weights_only=False)
        t = data["text"].float()
        i = data["image"].float()
        a = data["audio"].float()
        y = int(row["label_id"])
        vid = row.get("video_id") or Path(row["feature_pt"]).stem
        b = self._blip_for(str(vid))
        return t, i, a, b, y


class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, weight: torch.Tensor | None = None):
        super().__init__()
        self.gamma = gamma
        self.ce = nn.CrossEntropyLoss(weight=weight, reduction="none")

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ce_loss = self.ce(logits, target)
        pt = torch.exp(-ce_loss)
        return (((1 - pt) ** self.gamma) * ce_loss).mean()


class AM3StrongFusion(nn.Module):
    """Transformer 融合三模态；BLIP 侧车可选 late-concat 或作为第 4 个 token 参与自注意力。"""

    def __init__(
        self,
        in_dim: int = 512,
        d_model: int = 256,
        nhead: int = 4,
        nlayers: int = 2,
        n_classes: int = 5,
        dropout: float = 0.2,
        blip_dim: int = 0,
        *,
        blip_as_token: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.blip_dim = blip_dim
        self.blip_as_token = bool(blip_as_token) and blip_dim > 0
        self.proj_t = nn.Linear(in_dim, d_model)
        self.proj_i = nn.Linear(in_dim, d_model)
        self.proj_a = nn.Linear(in_dim, d_model)
        n_tok = 4 if self.blip_as_token else 3
        self.type_emb = nn.Parameter(torch.zeros(n_tok, d_model))
        self.blip_in = nn.Linear(blip_dim, d_model) if self.blip_as_token else None
        enc_layer = nn.TransformerEncoderLayer(
            d_model,
            nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.enc = nn.TransformerEncoder(enc_layer, num_layers=nlayers)
        final_in = d_model if self.blip_as_token else (d_model + blip_dim)
        self.head = nn.Sequential(
            nn.Linear(final_in, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, n_classes),
        )

    def forward(self, t: torch.Tensor, i: torch.Tensor, a: torch.Tensor, blip: torch.Tensor | None = None) -> torch.Tensor:
        xt, xi, xa = self.proj_t(t), self.proj_i(i), self.proj_a(a)
        if self.blip_as_token and self.blip_dim > 0:
            if blip is None:
                blip = torch.zeros(xt.size(0), self.blip_dim, device=xt.device, dtype=xt.dtype)
            blip = blip.to(device=xt.device, dtype=xt.dtype)
            if blip.shape[-1] != self.blip_dim:
                blip = (
                    F.pad(blip, (0, self.blip_dim - blip.shape[-1]))
                    if blip.shape[-1] < self.blip_dim
                    else blip[..., : self.blip_dim]
                )
            assert self.blip_in is not None
            xb = self.blip_in(blip)
            tok = torch.stack([xt, xi, xa, xb], dim=1) + self.type_emb.unsqueeze(0)
            h = self.enc(tok)
            p = h.mean(dim=1)
        else:
            tok = torch.stack([xt, xi, xa], dim=1) + self.type_emb.unsqueeze(0)
            h = self.enc(tok)
            p = h.mean(dim=1)
            if self.blip_dim > 0:
                if blip is None:
                    blip = torch.zeros(p.size(0), self.blip_dim, device=p.device, dtype=p.dtype)
                blip = blip.to(device=p.device, dtype=p.dtype)
                if blip.shape[-1] != self.blip_dim:
                    blip = (
                        F.pad(blip, (0, self.blip_dim - blip.shape[-1]))
                        if blip.shape[-1] < self.blip_dim
                        else blip[..., : self.blip_dim]
                    )
                p = torch.cat([p, blip], dim=-1)
        return self.head(p)


def _infer_num_classes(train_jsonl: Path) -> int:
    labels: set[int] = set()
    with train_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            labels.add(int(json.loads(s)["label_id"]))
    return max(labels) + 1 if labels else 1


def _compute_class_weights(
    rows: list[dict],
    n_classes: int,
    *,
    boost_class_ids: set[int] | None = None,
    boost_factor: float = 1.0,
) -> torch.Tensor:
    counts = torch.zeros(n_classes, dtype=torch.float32)
    for row in rows:
        counts[int(row["label_id"])] += 1.0
    counts = torch.clamp(counts, min=1.0)
    w = counts.sum() / (counts * n_classes)
    if boost_class_ids and boost_factor > 1.0:
        for cid in boost_class_ids:
            if 0 <= cid < n_classes:
                w[cid] *= float(boost_factor)
    return w


def _evaluate(model: AM3StrongFusion, loader: DataLoader, device: torch.device, n_classes: int):
    model.eval()
    total = correct = 0
    pred_by_cls = [0] * n_classes
    hit_by_cls = [0] * n_classes
    true_by_cls = [0] * n_classes
    conf = [[0] * n_classes for _ in range(n_classes)]
    with torch.inference_mode():
        for t, i, a, b, y in loader:
            t = t.to(device)
            i = i.to(device)
            a = a.to(device)
            b = b.to(device)
            y = y.to(device)
            logits = model(t, i, a, b)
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


def _collate_blip(batch):
    t, i, a, b, y = zip(*batch)
    return (
        torch.stack(t),
        torch.stack(i),
        torch.stack(a),
        torch.stack(b),
        torch.tensor(y, dtype=torch.long),
    )


def train_loop(args: argparse.Namespace) -> None:
    device = torch.device(args.device)
    blip_dir = Path(args.blip_cache_dir).resolve() if args.blip_cache_dir else None
    use_blip = blip_dir is not None
    blip_dim = 256 if use_blip else 0
    blip_as_token = bool(getattr(args, "blip_as_token", False)) and use_blip

    train_ds = TripletDatasetStrong(args.train_jsonl, blip_dir)
    val_ds = TripletDatasetStrong(args.val_jsonl, blip_dir)
    test_ds = TripletDatasetStrong(args.test_jsonl, blip_dir)

    n_classes = _infer_num_classes(args.train_jsonl)
    model = AM3StrongFusion(
        d_model=args.d_model,
        nhead=args.nhead,
        nlayers=args.nlayers,
        n_classes=n_classes,
        dropout=args.dropout,
        blip_dim=blip_dim,
        blip_as_token=blip_as_token,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    boost_ids: set[int] = set()
    if getattr(args, "boost_class_ids", ""):
        for x in str(args.boost_class_ids).split(","):
            s = x.strip()
            if not s:
                continue
            try:
                boost_ids.add(int(s))
            except ValueError:
                pass
    class_weights = (
        _compute_class_weights(
            train_ds.rows,
            n_classes,
            boost_class_ids=boost_ids,
            boost_factor=float(args.boost_factor),
        ).to(device)
        if args.use_class_weight
        else None
    )
    crit = nn.CrossEntropyLoss(weight=class_weights) if args.loss == "ce" else FocalLoss(gamma=args.focal_gamma, weight=class_weights)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, collate_fn=_collate_blip)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=_collate_blip)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=_collate_blip)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    best_val = -1.0
    best_path = args.out_dir / "am3_strong_best.pt"

    for ep in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        n = 0
        for t, i, a, b, y in train_loader:
            t = t.to(device)
            i = i.to(device)
            a = a.to(device)
            b = b.to(device)
            y = y.to(device)
            logits = model(t, i, a, b)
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
        "model": "AM3StrongFusion",
        "use_blip": use_blip,
        "blip_as_token": blip_as_token,
        "blip_cache_dir": str(blip_dir).replace("\\", "/") if blip_dir else None,
        "best_val_acc": best_val,
        "test_acc": test_m["acc"],
        "test_recall_macro": test_m["recall_macro"],
        "test_per_class": test_m["per_class"],
        "test_confusion_matrix": test_m["confusion_matrix"],
        "d_model": args.d_model,
        "nhead": args.nhead,
        "nlayers": args.nlayers,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "loss": args.loss,
        "use_class_weight": args.use_class_weight,
        "boost_class_ids": sorted(boost_ids),
        "boost_factor": float(args.boost_factor),
    }
    if class_weights is not None:
        report["class_weights"] = [float(x) for x in class_weights.detach().cpu().tolist()]
    report_path = args.out_dir / "am3_strong_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved model: {best_path}")
    print(f"saved report: {report_path}")


def main():
    root = Path(".")
    ap = argparse.ArgumentParser(description="AM3 Strong：Transformer 融合 + 可选 BLIP")
    ap.add_argument("--train-jsonl", type=Path, default=root / "data/processed_asr_dedup/train.jsonl")
    ap.add_argument("--val-jsonl", type=Path, default=root / "data/processed_asr_dedup/val.jsonl")
    ap.add_argument("--test-jsonl", type=Path, default=root / "data/processed_asr_dedup/test.jsonl")
    ap.add_argument("--out-dir", type=Path, default=root / "data/processed_asr_dedup/am3_strong")
    ap.add_argument("--blip-cache-dir", type=Path, default=None, help="若设置则读取侧车向量（256 维，cache_blip_manifest 产出）")
    ap.add_argument(
        "--blip-as-token",
        action="store_true",
        help="将侧车经 Linear 投影为第 4 个 token 参与 Transformer（推荐）；默认 False 为与旧版一致的 late-concat",
    )
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--nhead", type=int, default=4)
    ap.add_argument("--nlayers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--loss", type=str, default="ce", choices=["ce", "focal"])
    ap.add_argument("--focal-gamma", type=float, default=2.0)
    ap.add_argument("--use-class-weight", action="store_true")
    ap.add_argument("--boost-class-ids", type=str, default="", help="逗号分隔的类 id（如 3 或 3,4）")
    ap.add_argument("--boost-factor", type=float, default=1.0, help="对 boost 类额外放大权重倍数（>1 生效）")
    args = ap.parse_args()
    train_loop(args)


if __name__ == "__main__":
    main()
