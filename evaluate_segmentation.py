# -*- coding: utf-8 -*-
"""
Evaluate a V16 Dual-Branch SegFormer checkpoint on GT masks.

The evaluator reports positive-sample segmentation metrics and negative false
positive rates separately, matching the convention used in pseudo-mask
evaluation.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datasets.methane_pseudo_dataset_dual import MethanePseudoDualDatasetV4
from models.segformer_dual import SegFormerDualENH


IGNORE_INDEX = 255
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".PNG", ".JPG", ".TIF", ".TIFF")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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


def read_split_ids(path: Path) -> List[str]:
    ids: List[str] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                ids.append(Path(line.split()[0]).stem)
    return ids


def image_level_label(data_root: Path, image_id: str, positive_class: str, strict: bool) -> Optional[int]:
    xml_path = data_root / "Annotations" / f"{Path(image_id).stem}.xml"
    if not xml_path.exists():
        return None if strict else 0
    try:
        root = ET.parse(str(xml_path)).getroot()
    except Exception:
        return None
    target = positive_class.strip().lower()
    for obj in root.findall("object"):
        name = (obj.findtext("name") or "").strip().lower()
        if name == target:
            return 1
    return 0


def binary_metrics(pred: np.ndarray, gt: np.ndarray, eps: float = 1e-7) -> Dict[str, float]:
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    tp = int(np.logical_and(pred, gt).sum())
    fp = int(np.logical_and(pred, ~gt).sum())
    fn = int(np.logical_and(~pred, gt).sum())
    tn = int(np.logical_and(~pred, ~gt).sum())
    return {
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "tn": float(tn),
        "dice": float((2 * tp) / (2 * tp + fp + fn + eps)),
        "iou": float(tp / (tp + fp + fn + eps)),
        "precision": float(tp / (tp + fp + eps)),
        "recall": float(tp / (tp + fn + eps)),
        "pa": float((tp + tn) / (tp + tn + fp + fn + eps)),
    }


def label_components(mask: np.ndarray) -> tuple[np.ndarray, int]:
    count, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    return labels.astype(np.int32), int(count - 1)


def component_recall(pred: np.ndarray, gt: np.ndarray, min_hit_pixels: int = 3, min_hit_ratio: float = 0.01) -> float:
    labels, count = label_components(gt)
    if count == 0:
        return 0.0
    hit = 0
    for component_id in range(1, count + 1):
        component = labels == component_id
        area = int(component.sum())
        overlap = int(np.logical_and(pred, component).sum())
        if overlap >= min_hit_pixels and overlap / max(1, area) >= min_hit_ratio:
            hit += 1
    return float(hit / count)


def find_image(data_root: Path, image_id: str) -> Optional[Path]:
    root = data_root / "JPEGImages"
    for ext in IMAGE_EXTS:
        path = root / f"{image_id}{ext}"
        if path.exists():
            return path
    for ext in IMAGE_EXTS:
        matches = sorted(root.glob(f"*{image_id}*{ext}"))
        if matches:
            return matches[0]
    return None


def denormalize_image(tensor: torch.Tensor) -> np.ndarray:
    image = tensor.detach().cpu().numpy().transpose(1, 2, 0)
    mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
    return np.clip(image * std + mean, 0.0, 1.0)


def save_prediction_preview(
    output_path: Path,
    image: torch.Tensor,
    prob: np.ndarray,
    pred: np.ndarray,
    gt: np.ndarray,
) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt
    except Exception:
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 4, figsize=(13, 4))
    axes[0].imshow(denormalize_image(image))
    axes[0].set_title("Input")
    axes[1].imshow(prob, vmin=0.0, vmax=1.0, cmap="turbo")
    axes[1].set_title("FG prob")
    axes[2].imshow(pred, vmin=0, vmax=1, cmap="gray")
    axes[2].set_title("Pred")
    axes[3].imshow(gt, vmin=0, vmax=1, cmap="gray")
    axes[3].set_title("GT")
    for axis in axes:
        axis.axis("off")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def load_checkpoint_model(
    checkpoint_path: Path,
    pretrained_model: str,
    device: torch.device,
    num_classes: int,
    ignore_index: int,
) -> SegFormerDualENH:
    model = SegFormerDualENH(
        pretrained_model=pretrained_model,
        num_classes=num_classes,
        ignore_index=ignore_index,
    ).to(device)
    payload = torch.load(checkpoint_path, map_location=device)
    if isinstance(payload, dict):
        state = payload.get("model_state") or payload.get("state_dict") or payload
    else:
        state = payload
    if not isinstance(state, dict):
        raise TypeError(f"Unsupported checkpoint payload: {type(payload)!r}")
    cleaned = {key[7:] if key.startswith("module.") else key: value for key, value in state.items()}
    model.load_state_dict(cleaned, strict=False)
    model.eval()
    return model


def write_csv(rows: Sequence[Dict[str, object]], path: Path) -> None:
    if not rows:
        return
    columns: List[str] = []
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    with open(path, "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def mean_std(values: Sequence[float]) -> Dict[str, float]:
    return {
        "mean": float(np.mean(values)) if values else 0.0,
        "std": float(np.std(values)) if values else 0.0,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate V16 SegFormer checkpoint.")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--enh-root", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--pretrained-model", default="/home/rs/ly/clip-es-lora-v-0525/weights")
    parser.add_argument("--positive-class", default="methane plume")
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--num-classes", type=int, default=2)
    parser.add_argument("--ignore-index", type=int, default=255)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--use-argmax", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--strict-xml-label", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--preview-count", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    seed_everything(args.seed)

    requested_device = args.device.lower()
    if requested_device.startswith("cuda") and not torch.cuda.is_available():
        print("[Warning] CUDA unavailable; falling back to CPU.")
        requested_device = "cpu"
    device = torch.device(requested_device)

    data_root = Path(args.data_root)
    output_dir = Path(args.output_dir)
    pred_dir = output_dir / "pred_masks"
    preview_dir = output_dir / "previews"
    for path in (output_dir, pred_dir, preview_dir):
        path.mkdir(parents=True, exist_ok=True)

    split_path = split_file(data_root, args.split)
    image_ids = read_split_ids(split_path)
    labels = {
        image_id: image_level_label(
            data_root, image_id, args.positive_class, args.strict_xml_label
        )
        for image_id in image_ids
    }

    dataset = MethanePseudoDualDatasetV4(
        data_root=args.data_root,
        split_file=str(split_path),
        pseudo_mask_dir=str(data_root / "SegmentationClass"),
        enh_root=args.enh_root,
        image_size=args.image_size,
        ignore_index=args.ignore_index,
        use_nodata_ignore=True,
        mask_mode="gt",
        weak_fg_weight=1.0,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        drop_last=False,
    )

    model = load_checkpoint_model(
        checkpoint_path=Path(args.checkpoint),
        pretrained_model=args.pretrained_model,
        device=device,
        num_classes=args.num_classes,
        ignore_index=args.ignore_index,
    )

    print("=" * 100)
    print("EVALUATE V16 SEGFORMER")
    print(json.dumps({
        "checkpoint": args.checkpoint,
        "data_root": args.data_root,
        "enh_root": args.enh_root,
        "split": args.split,
        "split_file": str(split_path),
        "output_dir": str(output_dir),
        "threshold": args.threshold,
        "use_argmax": args.use_argmax,
    }, ensure_ascii=False, indent=2))
    print("=" * 100)

    rows: List[Dict[str, object]] = []
    pos_metrics: Dict[str, List[float]] = {
        "dice": [], "iou": [], "precision": [], "recall": [], "pa": [], "component_recall": []
    }
    neg_fp_ratios: List[float] = []
    neg_any_fp: List[float] = []
    micro = {"tp": 0.0, "fp": 0.0, "fn": 0.0, "tn": 0.0}
    preview_remaining = max(0, int(args.preview_count))

    with torch.inference_mode():
        for batch in tqdm(loader, desc=f"Evaluate {args.split}"):
            images = batch["image"].to(device, non_blocking=True)
            enh = batch["enh"].to(device, non_blocking=True)
            targets = batch["mask"].cpu().numpy()
            ids = list(batch["image_id"])

            logits = model(pixel_values=images, enh=enh)
            logits = F.interpolate(logits, size=targets.shape[-2:], mode="bilinear", align_corners=False)
            prob = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            if args.use_argmax:
                preds = torch.argmax(logits, dim=1).cpu().numpy().astype(np.uint8)
            else:
                preds = (prob >= float(args.threshold)).astype(np.uint8)

            for index, image_id in enumerate(ids):
                label = labels.get(image_id)
                if label is None:
                    continue
                target = targets[index]
                valid = target != args.ignore_index
                gt = (target == 1) & valid
                pred = (preds[index] == 1) & valid

                Image.fromarray((pred.astype(np.uint8) * 255), mode="L").save(pred_dir / f"{image_id}.png")

                metrics = binary_metrics(pred[valid], gt[valid])
                row: Dict[str, object] = {
                    "image_id": image_id,
                    "image_label": int(label),
                    "pred_fg_ratio": float(pred.sum() / max(1, valid.sum())),
                    "gt_fg_ratio": float(gt.sum() / max(1, valid.sum())),
                    **{key: metrics[key] for key in ("dice", "iou", "precision", "recall", "pa", "tp", "fp", "fn", "tn")},
                }

                if int(label) == 1:
                    comp = component_recall(pred, gt)
                    row["component_recall"] = comp
                    for key in ("dice", "iou", "precision", "recall", "pa"):
                        pos_metrics[key].append(float(metrics[key]))
                    pos_metrics["component_recall"].append(float(comp))
                    for key in micro:
                        micro[key] += float(metrics[key])
                else:
                    fp_ratio = float(pred.sum() / max(1, valid.sum()))
                    row["negative_fp_ratio"] = fp_ratio
                    neg_fp_ratios.append(fp_ratio)
                    neg_any_fp.append(float(pred.sum() > 0))

                rows.append(row)

                if preview_remaining > 0:
                    save_prediction_preview(
                        preview_dir / f"{image_id}.png",
                        image=batch["image"][index],
                        prob=prob[index],
                        pred=pred.astype(np.uint8),
                        gt=gt.astype(np.uint8),
                    )
                    preview_remaining -= 1

    write_csv(rows, output_dir / "per_image_metrics.csv")
    tp, fp, fn, tn = micro["tp"], micro["fp"], micro["fn"], micro["tn"]
    eps = 1e-7
    summary = {
        "split": args.split,
        "sample_count": len(rows),
        "positive_count": int(sum(1 for row in rows if int(row["image_label"]) == 1)),
        "negative_count": int(sum(1 for row in rows if int(row["image_label"]) == 0)),
        "positive_dice": mean_std(pos_metrics["dice"]),
        "positive_iou": mean_std(pos_metrics["iou"]),
        "positive_precision": mean_std(pos_metrics["precision"]),
        "positive_recall": mean_std(pos_metrics["recall"]),
        "positive_component_recall": mean_std(pos_metrics["component_recall"]),
        "micro_dice_pos": float((2 * tp) / (2 * tp + fp + fn + eps)),
        "micro_iou_pos": float(tp / (tp + fp + fn + eps)),
        "micro_precision_pos": float(tp / (tp + fp + eps)),
        "micro_recall_pos": float(tp / (tp + fn + eps)),
        "negative_fp_ratio": mean_std(neg_fp_ratios),
        "negative_any_fp_rate": mean_std(neg_any_fp),
        "threshold": args.threshold,
        "use_argmax": args.use_argmax,
    }
    with open(output_dir / "summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)

    print("=" * 100)
    print("Evaluation finished")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Per-image CSV: {output_dir / 'per_image_metrics.csv'}")
    print(f"Pred masks: {pred_dir}")
    print("=" * 100)


if __name__ == "__main__":
    main()
