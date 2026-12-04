# -*- coding: utf-8 -*-
"""
Train Dual-Branch SegFormer with V16 multilevel pseudo masks.

This script is standalone and does not modify existing project files.

Pseudo-mask convention:
    0   background
    1   strong plume foreground
    2   weak / low-density plume foreground
    255 ignore

Training target:
    0 -> background
    1 -> foreground, weight = 1.0
    2 -> foreground, weight = --weak-weight
    255 -> ignore_index
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datasets.methane_pseudo_dataset_dual import MethanePseudoDualDatasetV4
from models.segformer_dual import SegFormerDualENH


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def binary_seg_metrics(pred: np.ndarray, gt: np.ndarray, eps: float = 1e-7) -> Dict[str, float]:
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    tp = int(np.logical_and(pred, gt).sum())
    fp = int(np.logical_and(pred, ~gt).sum())
    fn = int(np.logical_and(~pred, gt).sum())
    tn = int(np.logical_and(~pred, ~gt).sum())
    dice = (2 * tp) / (2 * tp + fp + fn + eps)
    iou = tp / (tp + fp + fn + eps)
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    pa = (tp + tn) / (tp + tn + fp + fn + eps)
    return {
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "tn": float(tn),
        "dice": float(dice),
        "iou": float(iou),
        "precision": float(precision),
        "recall": float(recall),
        "pa": float(pa),
    }


def weighted_cross_entropy(
    logits: torch.Tensor,
    masks: torch.Tensor,
    weights: torch.Tensor,
    ignore_index: int = 255,
) -> torch.Tensor:
    loss_map = F.cross_entropy(logits, masks, ignore_index=ignore_index, reduction="none")
    valid = masks != ignore_index
    weighted = loss_map * weights * valid.float()
    return weighted.sum() / ((weights * valid.float()).sum() + 1e-6)


def weighted_dice_loss(
    logits: torch.Tensor,
    masks: torch.Tensor,
    weights: torch.Tensor,
    ignore_index: int = 255,
    eps: float = 1e-6,
) -> torch.Tensor:
    prob = torch.softmax(logits, dim=1)[:, 1]
    valid = masks != ignore_index
    target = (masks == 1).float()
    if valid.sum() == 0:
        return torch.tensor(0.0, device=logits.device)
    prob = prob[valid]
    target = target[valid]
    w = weights[valid]
    inter = (prob * target * w).sum()
    union = (prob * w).sum() + (target * w).sum()
    return 1.0 - (2 * inter + eps) / (union + eps)


def enh_physics_loss(
    logits: torch.Tensor,
    enh: torch.Tensor,
    masks: torch.Tensor,
    ignore_index: int = 255,
) -> torch.Tensor:
    prob = torch.softmax(logits, dim=1)[:, 1]
    enh_norm = enh[:, 0]
    anomaly = enh[:, 1]
    valid = masks != ignore_index
    if valid.sum() == 0:
        return torch.tensor(0.0, device=logits.device)
    physics_target = torch.clamp(0.6 * enh_norm + 0.4 * anomaly, 0.0, 1.0)
    return F.mse_loss(prob[valid], physics_target[valid])


def compute_total_loss(
    logits: torch.Tensor,
    masks: torch.Tensor,
    weights: torch.Tensor,
    enh: torch.Tensor,
    ignore_index: int,
    dice_weight: float,
    physics_weight: float,
) -> tuple[torch.Tensor, Dict[str, float]]:
    ce = weighted_cross_entropy(logits, masks, weights, ignore_index=ignore_index)
    dice = weighted_dice_loss(logits, masks, weights, ignore_index=ignore_index)
    if physics_weight > 0:
        phy = enh_physics_loss(logits, enh, masks, ignore_index=ignore_index)
    else:
        phy = torch.tensor(0.0, device=logits.device)
    loss = ce + float(dice_weight) * dice + float(physics_weight) * phy
    return loss, {
        "ce": float(ce.detach().cpu()),
        "dice_loss": float(dice.detach().cpu()),
        "physics_loss": float(phy.detach().cpu()),
    }


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    ignore_index: int,
    dice_weight: float,
    physics_weight: float,
    amp: bool,
) -> Dict[str, float]:
    model.train()
    scaler = torch.cuda.amp.GradScaler(enabled=amp)
    total_loss = total_ce = total_dice = total_phy = 0.0

    for batch in tqdm(loader, desc="Train"):
        images = batch["image"].to(device, non_blocking=True)
        enh = batch["enh"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True).long()
        weights = batch["weight"].to(device, non_blocking=True).float()

        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=amp):
            logits = model(pixel_values=images, enh=enh)
            logits = F.interpolate(logits, size=masks.shape[-2:], mode="bilinear", align_corners=False)
            loss, items = compute_total_loss(
                logits, masks, weights, enh, ignore_index, dice_weight, physics_weight
            )

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += float(loss.detach().cpu())
        total_ce += items["ce"]
        total_dice += items["dice_loss"]
        total_phy += items["physics_loss"]

    n = max(1, len(loader))
    return {
        "loss": total_loss / n,
        "ce": total_ce / n,
        "dice_loss": total_dice / n,
        "physics_loss": total_phy / n,
    }


@torch.no_grad()
def validate(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    ignore_index: int,
    dice_weight: float,
    physics_weight: float,
) -> Dict[str, float]:
    model.eval()
    totals = {"loss": 0.0, "ce": 0.0, "dice_loss": 0.0, "physics_loss": 0.0}
    per_image: Dict[str, List[float]] = {
        "dice": [], "iou": [], "precision": [], "recall": [], "pa": []
    }
    micro = {"tp": 0.0, "fp": 0.0, "fn": 0.0, "tn": 0.0}

    for batch in tqdm(loader, desc="Val"):
        images = batch["image"].to(device, non_blocking=True)
        enh = batch["enh"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True).long()
        weights = batch["weight"].to(device, non_blocking=True).float()

        logits = model(pixel_values=images, enh=enh)
        logits = F.interpolate(logits, size=masks.shape[-2:], mode="bilinear", align_corners=False)
        loss, items = compute_total_loss(
            logits, masks, weights, enh, ignore_index, dice_weight, physics_weight
        )
        totals["loss"] += float(loss.detach().cpu())
        totals["ce"] += items["ce"]
        totals["dice_loss"] += items["dice_loss"]
        totals["physics_loss"] += items["physics_loss"]

        preds = torch.argmax(logits, dim=1).cpu().numpy()
        targets = masks.cpu().numpy()
        for pred, target in zip(preds, targets):
            valid = target != ignore_index
            if valid.sum() == 0:
                continue
            metrics = binary_seg_metrics(pred[valid], target[valid] == 1)
            for key in per_image:
                per_image[key].append(metrics[key])
            for key in micro:
                micro[key] += metrics[key]

    n = max(1, len(loader))
    tp, fp, fn, tn = micro["tp"], micro["fp"], micro["fn"], micro["tn"]
    eps = 1e-7
    return {
        "loss": totals["loss"] / n,
        "ce": totals["ce"] / n,
        "dice_loss": totals["dice_loss"] / n,
        "physics_loss": totals["physics_loss"] / n,
        "dice": float(np.mean(per_image["dice"])) if per_image["dice"] else 0.0,
        "iou": float(np.mean(per_image["iou"])) if per_image["iou"] else 0.0,
        "precision": float(np.mean(per_image["precision"])) if per_image["precision"] else 0.0,
        "recall": float(np.mean(per_image["recall"])) if per_image["recall"] else 0.0,
        "pa": float(np.mean(per_image["pa"])) if per_image["pa"] else 0.0,
        "micro_dice": float((2 * tp) / (2 * tp + fp + fn + eps)),
        "micro_iou": float(tp / (tp + fp + fn + eps)),
        "micro_precision": float(tp / (tp + fp + eps)),
        "micro_recall": float(tp / (tp + fn + eps)),
    }


def plot_curve(values: Sequence[float], save_path: Path, ylabel: str) -> None:
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, len(values) + 1), values, linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=220, bbox_inches="tight")
    plt.close()


def write_csv_row(path: Path, row: Dict[str, object], write_header: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train SegFormer with V16 multilevel pseudo masks.")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--enh-root", required=True)
    parser.add_argument("--pseudo-dir", required=True)
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--val-split", default="val")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--pretrained-model", default="/home/rs/ly/clip-es-lora-v-0525/weights")
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--num-classes", type=int, default=2)
    parser.add_argument("--ignore-index", type=int, default=255)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--weak-weight", type=float, default=0.4)
    parser.add_argument("--dice-weight", type=float, default=0.5)
    parser.add_argument("--physics-weight", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    return parser


def split_file(data_root: Path, split: str) -> Path:
    path = Path(split)
    if path.exists():
        return path
    candidates = [
        data_root / "ImageSets" / "Main" / f"{split}.txt",
        data_root / "ImageSets" / "Segmentation" / f"{split}.txt",
        data_root / "ImageSets" / f"{split}.txt",
    ]
    found = next((item for item in candidates if item.exists()), None)
    if found is None:
        raise FileNotFoundError("Cannot find split file. Tried:\n" + "\n".join(str(p) for p in candidates))
    return found


def main() -> None:
    args = build_parser().parse_args()
    seed_everything(args.seed)

    requested_device = args.device.lower()
    if requested_device.startswith("cuda") and not torch.cuda.is_available():
        print("[Warning] CUDA unavailable; falling back to CPU.")
        requested_device = "cpu"
    device = torch.device(requested_device)
    amp = bool(args.amp and device.type == "cuda")

    data_root = Path(args.data_root)
    output_dir = Path(args.output_dir)
    log_dir = output_dir / "logs"
    curve_dir = output_dir / "curves"
    ckpt_dir = output_dir / "checkpoints"
    for path in (output_dir, log_dir, curve_dir, ckpt_dir):
        path.mkdir(parents=True, exist_ok=True)

    train_split_file = split_file(data_root, args.train_split)
    val_split_file = split_file(data_root, args.val_split)
    val_mask_dir = data_root / "SegmentationClass"

    config = vars(args).copy()
    config.update({
        "train_split_file": str(train_split_file),
        "val_split_file": str(val_split_file),
        "val_mask_dir": str(val_mask_dir),
        "device_resolved": str(device),
        "amp_resolved": amp,
    })
    with open(output_dir / "training_config.json", "w", encoding="utf-8") as handle:
        json.dump(config, handle, ensure_ascii=False, indent=2)

    print("=" * 100)
    print("TRAIN SEGFORMER WITH V16 MULTILEVEL PSEUDO MASKS")
    print(json.dumps(config, ensure_ascii=False, indent=2))
    print("=" * 100)

    train_dataset = MethanePseudoDualDatasetV4(
        data_root=args.data_root,
        split_file=str(train_split_file),
        pseudo_mask_dir=args.pseudo_dir,
        enh_root=args.enh_root,
        image_size=args.image_size,
        ignore_index=args.ignore_index,
        use_nodata_ignore=True,
        mask_mode="pseudo",
        weak_fg_weight=args.weak_weight,
    )
    val_dataset = MethanePseudoDualDatasetV4(
        data_root=args.data_root,
        split_file=str(val_split_file),
        pseudo_mask_dir=str(val_mask_dir),
        enh_root=args.enh_root,
        image_size=args.image_size,
        ignore_index=args.ignore_index,
        use_nodata_ignore=True,
        mask_mode="gt",
        weak_fg_weight=args.weak_weight,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        drop_last=False,
    )

    model = SegFormerDualENH(
        pretrained_model=args.pretrained_model,
        num_classes=args.num_classes,
        ignore_index=args.ignore_index,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    metric_names = [
        "train_loss", "train_ce", "train_dice_loss", "train_physics_loss",
        "val_loss", "val_ce", "val_dice_loss", "val_physics_loss",
        "val_dice", "val_iou", "val_precision", "val_recall", "val_pa",
        "val_micro_dice", "val_micro_iou", "val_micro_precision", "val_micro_recall",
    ]
    history: Dict[str, List[float]] = {name: [] for name in metric_names}
    log_csv = log_dir / "train_log.csv"
    if log_csv.exists():
        log_csv.unlink()

    best_dice = -1.0
    best_iou = -1.0
    best_micro_dice = -1.0

    for epoch in range(1, args.epochs + 1):
        print("=" * 100)
        print(f"Epoch [{epoch}/{args.epochs}]")
        train_stats = train_one_epoch(
            model, train_loader, optimizer, device,
            args.ignore_index, args.dice_weight, args.physics_weight, amp,
        )
        val_stats = validate(
            model, val_loader, device,
            args.ignore_index, args.dice_weight, args.physics_weight,
        )
        lr = float(optimizer.param_groups[0]["lr"])

        row = {
            "epoch": epoch,
            "lr": lr,
            "train_loss": train_stats["loss"],
            "train_ce": train_stats["ce"],
            "train_dice_loss": train_stats["dice_loss"],
            "train_physics_loss": train_stats["physics_loss"],
            "val_loss": val_stats["loss"],
            "val_ce": val_stats["ce"],
            "val_dice_loss": val_stats["dice_loss"],
            "val_physics_loss": val_stats["physics_loss"],
            "val_dice": val_stats["dice"],
            "val_iou": val_stats["iou"],
            "val_precision": val_stats["precision"],
            "val_recall": val_stats["recall"],
            "val_pa": val_stats["pa"],
            "val_micro_dice": val_stats["micro_dice"],
            "val_micro_iou": val_stats["micro_iou"],
            "val_micro_precision": val_stats["micro_precision"],
            "val_micro_recall": val_stats["micro_recall"],
        }
        write_csv_row(log_csv, row, write_header=(epoch == 1))

        for name in metric_names:
            history[name].append(float(row[name]))

        print(
            f"Train loss={row['train_loss']:.6f} CE={row['train_ce']:.6f} "
            f"DiceLoss={row['train_dice_loss']:.6f} Phy={row['train_physics_loss']:.6f}"
        )
        print(
            f"Val Dice={row['val_dice']:.6f} IoU={row['val_iou']:.6f} "
            f"Prec={row['val_precision']:.6f} Recall={row['val_recall']:.6f} "
            f"MicroDice={row['val_micro_dice']:.6f}"
        )

        checkpoint_payload = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "config": config,
            "metrics": row,
        }
        torch.save(checkpoint_payload, ckpt_dir / "latest_model.pt")

        if row["val_dice"] > best_dice:
            best_dice = row["val_dice"]
            torch.save(checkpoint_payload, ckpt_dir / "best_by_dice.pt")
            print(f"[Saved] best_by_dice.pt dice={best_dice:.6f}")
        if row["val_iou"] > best_iou:
            best_iou = row["val_iou"]
            torch.save(checkpoint_payload, ckpt_dir / "best_by_iou.pt")
            print(f"[Saved] best_by_iou.pt iou={best_iou:.6f}")
        if row["val_micro_dice"] > best_micro_dice:
            best_micro_dice = row["val_micro_dice"]
            torch.save(checkpoint_payload, ckpt_dir / "best_by_micro_dice.pt")
            print(f"[Saved] best_by_micro_dice.pt micro_dice={best_micro_dice:.6f}")

        if epoch % 5 == 0:
            torch.save(checkpoint_payload, ckpt_dir / f"epoch_{epoch:03d}.pt")

    for name, values in history.items():
        plot_curve(values, curve_dir / f"{name}.png", name)

    summary = {
        "best_dice": best_dice,
        "best_iou": best_iou,
        "best_micro_dice": best_micro_dice,
        "log_csv": str(log_csv),
        "checkpoints": str(ckpt_dir),
    }
    with open(output_dir / "training_summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)

    print("=" * 100)
    print("Training finished")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("=" * 100)


if __name__ == "__main__":
    main()
