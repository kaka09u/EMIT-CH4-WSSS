# -*- coding: utf-8 -*-
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List

import cv2
import numpy as np
import torch

try:
    from sklearn.metrics import (
        average_precision_score,
        balanced_accuracy_score,
        precision_recall_fscore_support,
        roc_auc_score,
    )
    HAS_SKLEARN = True
except Exception:
    HAS_SKLEARN = False

try:
    from utils.mask_utils import load_plm_mask as project_load_plm_mask
except Exception:
    project_load_plm_mask = None


def load_plm_mask(mask_dir: str | Path, image_id: str):
    if project_load_plm_mask is not None:
        try:
            mask = project_load_plm_mask(str(mask_dir), image_id)
            if mask is not None:
                return (np.asarray(mask) > 0).astype(np.uint8)
        except Exception:
            pass

    root = Path(mask_dir)
    stem = Path(str(image_id)).stem
    for ext in (".png", ".tif", ".tiff", ".jpg", ".jpeg", ".bmp"):
        path = root / f"{stem}{ext}"
        if not path.exists():
            continue
        mask = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if mask is None:
            continue
        if mask.ndim == 3:
            mask = mask[..., 0]
        return (mask > 0).astype(np.uint8)
    return None


def safe_div(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator > 0 else 0.0


def classification_metrics(
    labels: np.ndarray,
    predictions: np.ndarray,
    positive_probabilities: np.ndarray,
    mean_loss: float,
) -> Dict[str, float]:
    labels = labels.astype(np.int64)
    predictions = predictions.astype(np.int64)
    positive_probabilities = positive_probabilities.astype(np.float64)

    tp = int(np.logical_and(labels == 1, predictions == 1).sum())
    fp = int(np.logical_and(labels == 0, predictions == 1).sum())
    fn = int(np.logical_and(labels == 1, predictions == 0).sum())
    tn = int(np.logical_and(labels == 0, predictions == 0).sum())

    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    specificity = safe_div(tn, tn + fp)
    f1 = safe_div(2 * precision * recall, precision + recall)
    beta2 = 4.0
    f2 = safe_div(
        (1.0 + beta2) * precision * recall,
        beta2 * precision + recall,
    )
    accuracy = safe_div(tp + tn, len(labels))
    balanced = 0.5 * (recall + specificity)

    negative_precision = safe_div(tn, tn + fn)
    negative_recall = specificity
    negative_f1 = safe_div(
        2 * negative_precision * negative_recall,
        negative_precision + negative_recall,
    )
    macro_f1 = 0.5 * (f1 + negative_f1)

    auroc = float("nan")
    auprc = float("nan")
    if HAS_SKLEARN and len(np.unique(labels)) == 2:
        auroc = float(roc_auc_score(labels, positive_probabilities))
        auprc = float(average_precision_score(labels, positive_probabilities))

    pos_values = positive_probabilities[labels == 1]
    neg_values = positive_probabilities[labels == 0]
    mean_pos = float(pos_values.mean()) if pos_values.size else float("nan")
    mean_neg = float(neg_values.mean()) if neg_values.size else float("nan")
    probability_gap = mean_pos - mean_neg

    return {
        "val_loss": float(mean_loss),
        "val_acc": accuracy,
        "val_balanced_acc": balanced,
        "val_precision_cls": precision,
        "val_recall_cls": recall,
        "val_specificity_cls": specificity,
        "val_f1_cls": f1,
        "val_f2_cls": f2,
        "val_macro_f1": macro_f1,
        "val_auroc": auroc,
        "val_auprc": auprc,
        "mean_plume_prob_pos": mean_pos,
        "mean_plume_prob_neg": mean_neg,
        "probability_gap": probability_gap,
        "val_tp": float(tp),
        "val_fp": float(fp),
        "val_fn": float(fn),
        "val_tn": float(tn),
    }


def binary_metrics(
    prediction: np.ndarray,
    target: np.ndarray,
    valid: np.ndarray | None = None,
) -> Dict[str, float]:
    pred = prediction.astype(bool)
    gt = target.astype(bool)
    if valid is not None:
        valid = valid.astype(bool)
        pred = pred[valid]
        gt = gt[valid]

    intersection = int(np.logical_and(pred, gt).sum())
    pred_sum = int(pred.sum())
    gt_sum = int(gt.sum())
    union = int(np.logical_or(pred, gt).sum())

    dice = safe_div(2 * intersection, pred_sum + gt_sum)
    iou = safe_div(intersection, union)
    precision = safe_div(intersection, pred_sum)
    recall = safe_div(intersection, gt_sum)
    return {
        "dice": dice,
        "iou": iou,
        "precision": precision,
        "recall": recall,
        "intersection": float(intersection),
        "pred_sum": float(pred_sum),
        "gt_sum": float(gt_sum),
        "union": float(union),
    }


def component_statistics(
    prediction: np.ndarray,
    target: np.ndarray,
    min_area: int,
    coverage_threshold: float,
) -> Dict[str, float]:
    num_labels, components = cv2.connectedComponents(
        target.astype(np.uint8),
        connectivity=8,
    )
    total = 0
    hit_any = 0
    hit_coverage = 0

    for component_id in range(1, num_labels):
        component = components == component_id
        area = int(component.sum())
        if area < min_area:
            continue
        total += 1
        overlap = int(np.logical_and(prediction > 0, component).sum())
        if overlap > 0:
            hit_any += 1
        coverage = safe_div(overlap, area)
        if coverage >= coverage_threshold:
            hit_coverage += 1

    return {
        "component_total": float(total),
        "component_hit_any": float(hit_any),
        "component_hit_coverage": float(hit_coverage),
    }


@dataclass
class PixelAccumulator:
    positive_count: int = 0
    negative_count: int = 0
    missing_positive_masks: int = 0
    empty_positive_masks: int = 0

    raw_dice: List[float] = field(default_factory=list)
    raw_iou: List[float] = field(default_factory=list)
    raw_precision: List[float] = field(default_factory=list)
    raw_recall: List[float] = field(default_factory=list)
    raw_auprc: List[float] = field(default_factory=list)

    gated_dice: List[float] = field(default_factory=list)
    gated_iou: List[float] = field(default_factory=list)
    gated_precision: List[float] = field(default_factory=list)
    gated_recall: List[float] = field(default_factory=list)
    gated_auprc: List[float] = field(default_factory=list)

    positive_pred_area: List[float] = field(default_factory=list)
    gated_positive_pred_area: List[float] = field(default_factory=list)
    negative_fp_area: List[float] = field(default_factory=list)
    gated_negative_fp_area: List[float] = field(default_factory=list)
    negative_any_fp: List[float] = field(default_factory=list)
    gated_negative_any_fp: List[float] = field(default_factory=list)

    raw_intersection: float = 0.0
    raw_pred_sum: float = 0.0
    raw_gt_sum: float = 0.0
    gated_intersection: float = 0.0
    gated_pred_sum: float = 0.0
    gated_gt_sum: float = 0.0

    component_total: float = 0.0
    component_hit_any: float = 0.0
    component_hit_coverage: float = 0.0
    gated_component_total: float = 0.0
    gated_component_hit_any: float = 0.0
    gated_component_hit_coverage: float = 0.0

    positive_sample_hit: int = 0
    gated_positive_sample_hit: int = 0

    gate_changed_samples: int = 0
    gate_changed_positive_samples: int = 0
    gate_changed_negative_samples: int = 0


def _valid_ratio(mask: np.ndarray, valid: np.ndarray | None) -> float:
    if valid is None:
        return float(mask.mean())
    valid = valid.astype(bool)
    if valid.sum() == 0:
        return 0.0
    return float(mask[valid].mean())


def pixel_average_precision(
    score: np.ndarray,
    target: np.ndarray,
    valid: np.ndarray | None = None,
) -> float:
    """Per-image pixel AP, independent of the fixed CAM threshold."""
    if not HAS_SKLEARN:
        return float("nan")

    values = np.asarray(score, dtype=np.float64)
    labels = np.asarray(target, dtype=np.uint8)
    if valid is not None:
        keep = np.asarray(valid).astype(bool)
        values = values[keep]
        labels = labels[keep]
    else:
        values = values.reshape(-1)
        labels = labels.reshape(-1)

    if values.size == 0 or labels.sum() == 0:
        return float("nan")
    return float(average_precision_score(labels, values))


def update_pixel_accumulator(
    accumulator: PixelAccumulator,
    raw_prediction: np.ndarray,
    gated_prediction: np.ndarray,
    raw_score: np.ndarray,
    gated_score: np.ndarray,
    gt_mask: np.ndarray,
    label: int,
    positive_index: int,
    valid_mask: np.ndarray | None,
    min_component_area: int,
    component_coverage_threshold: float,
):
    gate_changed = bool(np.any(raw_prediction != gated_prediction))
    accumulator.gate_changed_samples += int(gate_changed)

    if label == positive_index:
        accumulator.positive_count += 1
        accumulator.gate_changed_positive_samples += int(gate_changed)

        raw = binary_metrics(raw_prediction, gt_mask, valid_mask)
        gated = binary_metrics(gated_prediction, gt_mask, valid_mask)

        accumulator.raw_dice.append(raw["dice"])
        accumulator.raw_iou.append(raw["iou"])
        accumulator.raw_precision.append(raw["precision"])
        accumulator.raw_recall.append(raw["recall"])
        raw_ap = pixel_average_precision(raw_score, gt_mask, valid_mask)
        if np.isfinite(raw_ap):
            accumulator.raw_auprc.append(raw_ap)

        accumulator.gated_dice.append(gated["dice"])
        accumulator.gated_iou.append(gated["iou"])
        accumulator.gated_precision.append(gated["precision"])
        accumulator.gated_recall.append(gated["recall"])
        gated_ap = pixel_average_precision(gated_score, gt_mask, valid_mask)
        if np.isfinite(gated_ap):
            accumulator.gated_auprc.append(gated_ap)

        accumulator.positive_pred_area.append(
            _valid_ratio(raw_prediction, valid_mask)
        )
        accumulator.gated_positive_pred_area.append(
            _valid_ratio(gated_prediction, valid_mask)
        )

        accumulator.raw_intersection += raw["intersection"]
        accumulator.raw_pred_sum += raw["pred_sum"]
        accumulator.raw_gt_sum += raw["gt_sum"]
        accumulator.gated_intersection += gated["intersection"]
        accumulator.gated_pred_sum += gated["pred_sum"]
        accumulator.gated_gt_sum += gated["gt_sum"]

        accumulator.positive_sample_hit += int(raw["intersection"] > 0)
        accumulator.gated_positive_sample_hit += int(
            gated["intersection"] > 0
        )

        raw_components = component_statistics(
            raw_prediction,
            gt_mask,
            min_component_area,
            component_coverage_threshold,
        )
        gated_components = component_statistics(
            gated_prediction,
            gt_mask,
            min_component_area,
            component_coverage_threshold,
        )
        accumulator.component_total += raw_components["component_total"]
        accumulator.component_hit_any += raw_components["component_hit_any"]
        accumulator.component_hit_coverage += raw_components[
            "component_hit_coverage"
        ]
        accumulator.gated_component_total += gated_components[
            "component_total"
        ]
        accumulator.gated_component_hit_any += gated_components[
            "component_hit_any"
        ]
        accumulator.gated_component_hit_coverage += gated_components[
            "component_hit_coverage"
        ]
    else:
        accumulator.negative_count += 1
        accumulator.gate_changed_negative_samples += int(gate_changed)

        raw_ratio = _valid_ratio(raw_prediction, valid_mask)
        gated_ratio = _valid_ratio(gated_prediction, valid_mask)
        accumulator.negative_fp_area.append(raw_ratio)
        accumulator.gated_negative_fp_area.append(gated_ratio)
        accumulator.negative_any_fp.append(float(raw_ratio > 0))
        accumulator.gated_negative_any_fp.append(float(gated_ratio > 0))


def _mean(values: List[float]) -> float:
    return float(np.mean(values)) if values else 0.0


def _median(values: List[float]) -> float:
    return float(np.median(values)) if values else 0.0


def _percentile(values: List[float], q: float) -> float:
    return float(np.percentile(values, q)) if values else 0.0


def finalize_pixel_metrics(acc: PixelAccumulator) -> Dict[str, float]:
    total_samples = acc.positive_count + acc.negative_count
    raw_micro_dice = safe_div(
        2 * acc.raw_intersection,
        acc.raw_pred_sum + acc.raw_gt_sum,
    )
    gated_micro_dice = safe_div(
        2 * acc.gated_intersection,
        acc.gated_pred_sum + acc.gated_gt_sum,
    )

    return {
        "pixel_val_positive_count": float(acc.positive_count),
        "pixel_val_negative_count": float(acc.negative_count),
        "pixel_val_missing_positive_masks": float(
            acc.missing_positive_masks
        ),
        "pixel_val_empty_positive_masks": float(
            acc.empty_positive_masks
        ),
        "cam_dice_pos": _mean(acc.raw_dice),
        "cam_iou_pos": _mean(acc.raw_iou),
        "cam_precision_pos": _mean(acc.raw_precision),
        "cam_recall_pos": _mean(acc.raw_recall),
        "cam_auprc_pos": _mean(acc.raw_auprc),
        "cam_median_dice_pos": _median(acc.raw_dice),
        "cam_dice_p25_pos": _percentile(acc.raw_dice, 25),
        "cam_dice_p75_pos": _percentile(acc.raw_dice, 75),
        "cam_micro_dice_pos": raw_micro_dice,
        "gated_cam_dice_pos": _mean(acc.gated_dice),
        "gated_cam_iou_pos": _mean(acc.gated_iou),
        "gated_cam_precision_pos": _mean(acc.gated_precision),
        "gated_cam_recall_pos": _mean(acc.gated_recall),
        "gated_cam_auprc_pos": _mean(acc.gated_auprc),
        "gated_cam_median_dice_pos": _median(acc.gated_dice),
        "gated_cam_micro_dice_pos": gated_micro_dice,
        "cam_positive_pred_area_ratio": _mean(
            acc.positive_pred_area
        ),
        "gated_cam_positive_pred_area_ratio": _mean(
            acc.gated_positive_pred_area
        ),
        "cam_sample_hit_rate_pos": safe_div(
            acc.positive_sample_hit,
            acc.positive_count,
        ),
        "gated_cam_sample_hit_rate_pos": safe_div(
            acc.gated_positive_sample_hit,
            acc.positive_count,
        ),
        "cam_component_recall_pos": safe_div(
            acc.component_hit_any,
            acc.component_total,
        ),
        "cam_component_coverage_recall_pos": safe_div(
            acc.component_hit_coverage,
            acc.component_total,
        ),
        "gated_cam_component_recall_pos": safe_div(
            acc.gated_component_hit_any,
            acc.gated_component_total,
        ),
        "gated_cam_component_coverage_recall_pos": safe_div(
            acc.gated_component_hit_coverage,
            acc.gated_component_total,
        ),
        "cam_neg_mean_fp_ratio": _mean(acc.negative_fp_area),
        "cam_neg_p95_fp_ratio": _percentile(
            acc.negative_fp_area,
            95,
        ),
        "cam_neg_any_fp_rate": _mean(acc.negative_any_fp),
        "gated_cam_neg_mean_fp_ratio": _mean(
            acc.gated_negative_fp_area
        ),
        "gated_cam_neg_p95_fp_ratio": _percentile(
            acc.gated_negative_fp_area,
            95,
        ),
        "gated_cam_neg_any_fp_rate": _mean(
            acc.gated_negative_any_fp
        ),
        "gate_changed_sample_rate": safe_div(
            acc.gate_changed_samples,
            total_samples,
        ),
        "gate_changed_positive_rate": safe_div(
            acc.gate_changed_positive_samples,
            acc.positive_count,
        ),
        "gate_changed_negative_rate": safe_div(
            acc.gate_changed_negative_samples,
            acc.negative_count,
        ),
    }


@dataclass
class CamResponseAccumulator:
    positive_mean: List[float] = field(default_factory=list)
    positive_max: List[float] = field(default_factory=list)
    positive_p90: List[float] = field(default_factory=list)
    positive_above_threshold: List[float] = field(default_factory=list)
    negative_mean: List[float] = field(default_factory=list)
    negative_max: List[float] = field(default_factory=list)
    negative_p90: List[float] = field(default_factory=list)
    negative_above_threshold: List[float] = field(default_factory=list)


def update_cam_response_accumulator(
    accumulator: CamResponseAccumulator,
    cam: np.ndarray,
    label: int,
    positive_index: int,
    valid_mask: np.ndarray | None,
    threshold: float,
):
    values = np.asarray(cam, dtype=np.float32)
    if valid_mask is not None:
        valid = valid_mask.astype(bool)
        values = values[valid]
    else:
        values = values.reshape(-1)

    if values.size == 0:
        return

    mean_value = float(np.mean(values))
    max_value = float(np.max(values))
    p90_value = float(np.percentile(values, 90))
    above = float(np.mean(values >= threshold))

    if label == positive_index:
        accumulator.positive_mean.append(mean_value)
        accumulator.positive_max.append(max_value)
        accumulator.positive_p90.append(p90_value)
        accumulator.positive_above_threshold.append(above)
    else:
        accumulator.negative_mean.append(mean_value)
        accumulator.negative_max.append(max_value)
        accumulator.negative_p90.append(p90_value)
        accumulator.negative_above_threshold.append(above)


def finalize_cam_response_metrics(
    accumulator: CamResponseAccumulator,
) -> Dict[str, float]:
    return {
        "response_pos_mean": _mean(accumulator.positive_mean),
        "response_pos_max": _mean(accumulator.positive_max),
        "response_pos_p90": _mean(accumulator.positive_p90),
        "response_pos_above_threshold_ratio": _mean(
            accumulator.positive_above_threshold
        ),
        "response_neg_mean": _mean(accumulator.negative_mean),
        "response_neg_max": _mean(accumulator.negative_max),
        "response_neg_p90": _mean(accumulator.negative_p90),
        "response_neg_above_threshold_ratio": _mean(
            accumulator.negative_above_threshold
        ),
    }


def prefix_branch_metrics(metrics: Dict[str, float], branch: str) -> Dict[str, float]:
    """
    将 finalize_pixel_metrics 的字段改为分支字段，例如：
      cam_dice_pos -> global_cam_dice_pos
      gated_cam_dice_pos -> global_gated_cam_dice_pos
    """
    result: Dict[str, float] = {}
    for key, value in metrics.items():
        if key.startswith("gated_cam_"):
            new_key = f"{branch}_gated_cam_{key[len('gated_cam_'):]}"
        elif key.startswith("cam_"):
            new_key = f"{branch}_cam_{key[len('cam_'):]}"
        elif key.startswith("gate_changed_"):
            new_key = f"{branch}_{key}"
        elif key.startswith("pixel_val_"):
            new_key = f"{branch}_{key}"
        else:
            new_key = f"{branch}_{key}"
        result[new_key] = value
    return result


def prefix_response_metrics(metrics: Dict[str, float], branch: str) -> Dict[str, float]:
    return {f"{branch}_{key}": value for key, value in metrics.items()}

