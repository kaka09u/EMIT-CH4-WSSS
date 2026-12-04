# -*- coding: utf-8 -*-
from __future__ import annotations

import math
from contextlib import nullcontext
from typing import Dict

import cv2
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from .data import smooth_fill_nodata
from .losses import select_positive_view_margin
from .metrics import (
    CamResponseAccumulator,
    PixelAccumulator,
    classification_metrics,
    finalize_cam_response_metrics,
    finalize_pixel_metrics,
    load_plm_mask,
    prefix_branch_metrics,
    prefix_response_metrics,
    update_cam_response_accumulator,
    update_pixel_accumulator,
)


def seed_everything(seed: int, deterministic: bool = True):
    import os
    import random

    if deterministic:
        # Required by CUDA >= 10.2 for deterministic cuBLAS matmul/bmm.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:
            pass
    else:
        torch.backends.cudnn.benchmark = True


def build_optimizer(model: nn.Module, cfg):
    parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]
    if not parameters:
        raise RuntimeError("No trainable parameters were found.")
    return torch.optim.AdamW(
        parameters,
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )


def build_scheduler(optimizer, cfg):
    def lr_lambda(epoch_index: int):
        epoch = epoch_index + 1
        if epoch <= cfg.warmup_epochs:
            return epoch / max(1, cfg.warmup_epochs)

        progress = (
            epoch - cfg.warmup_epochs
        ) / max(1, cfg.epochs - cfg.warmup_epochs)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return cfg.min_lr_ratio + (1.0 - cfg.min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def get_amp_settings(cfg, device: torch.device):
    enabled = bool(cfg.use_amp and device.type == "cuda")
    if not enabled:
        return False, torch.float32, None

    use_bf16 = bool(
        cfg.prefer_bf16
        and hasattr(torch.cuda, "is_bf16_supported")
        and torch.cuda.is_bf16_supported()
    )
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    try:
        scaler = torch.amp.GradScaler(
            "cuda",
            enabled=dtype == torch.float16,
        )
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(
            enabled=dtype == torch.float16
        )
    return True, dtype, scaler


def autocast_context(enabled: bool, dtype: torch.dtype, device: torch.device):
    if not enabled:
        return nullcontext()
    return torch.autocast(
        device_type=device.type,
        dtype=dtype,
        enabled=True,
    )


def _to_device_nodata(batch, device):
    nodata = batch.get("nodata_mask")
    if nodata is None:
        return None
    return nodata.to(device, non_blocking=True)


def _update_token_diagnostics(
    accumulator: Dict[str, float],
    outputs: Dict[str, torch.Tensor],
    labels: torch.Tensor,
    positive_index: int,
    background_index: int,
    cfg,
):
    with torch.no_grad():
        positive = labels == positive_index
        negative = labels == background_index

        if positive.any():
            selected = select_positive_view_margin(
                outputs,
                labels,
                positive_index,
            )[positive].flatten(1)
            top_k = max(
                1,
                int(round(selected.shape[1] * cfg.positive_top_ratio)),
            )
            bottom_k = max(
                1,
                int(round(selected.shape[1] * cfg.positive_bottom_ratio)),
            )
            top = torch.topk(selected, top_k, dim=1).values.mean(dim=1)
            bottom = torch.topk(
                selected,
                bottom_k,
                dim=1,
                largest=False,
            ).values.mean(dim=1)
            accumulator["positive_top_sum"] += float(top.sum().item())
            accumulator["positive_bottom_sum"] += float(bottom.sum().item())
            accumulator["positive_gap_sum"] += float((top - bottom).sum().item())
            accumulator["positive_count"] += int(top.numel())

        if negative.any():
            margins = outputs["view_margin"][negative].flatten(1)
            top_k = max(1, int(round(margins.shape[1] * 0.10)))
            strongest = torch.topk(
                margins,
                top_k,
                dim=1,
            ).values.mean(dim=1)
            accumulator["negative_top_sum"] += float(strongest.sum().item())
            accumulator["negative_count"] += int(strongest.numel())


def _finalize_token_diagnostics(accumulator: Dict[str, float], prefix: str):
    pos_count = max(accumulator["positive_count"], 1)
    neg_count = max(accumulator["negative_count"], 1)
    return {
        f"{prefix}_positive_top_logit": (
            accumulator["positive_top_sum"] / pos_count
        ),
        f"{prefix}_positive_bottom_logit": (
            accumulator["positive_bottom_sum"] / pos_count
        ),
        f"{prefix}_positive_token_gap": (
            accumulator["positive_gap_sum"] / pos_count
        ),
        f"{prefix}_negative_top_logit": (
            accumulator["negative_top_sum"] / neg_count
        ),
    }


def train_one_epoch(
    model,
    loader,
    optimizer,
    scheduler,
    loss_function,
    device,
    cfg,
    epoch: int,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    scaler,
    positive_index: int,
    background_index: int,
):
    model.train()

    loss_sums: Dict[str, float] = {}
    token_acc = {
        "positive_top_sum": 0.0,
        "positive_bottom_sum": 0.0,
        "positive_gap_sum": 0.0,
        "positive_count": 0,
        "negative_top_sum": 0.0,
        "negative_count": 0,
    }
    batch_count = 0
    effective_topk_sum = 0.0
    local_count_sum = 0.0

    progress = tqdm(
        loader,
        desc=f"{cfg.experiment_name} [{epoch}/{cfg.epochs}]",
        leave=False,
    )
    for batch in progress:
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        nodata = _to_device_nodata(batch, device)
        images = smooth_fill_nodata(images, nodata)

        optimizer.zero_grad(set_to_none=True)

        with autocast_context(amp_enabled, amp_dtype, device):
            outputs = model(images)
            flipped_outputs = None
            if cfg.use_equivariance_loss:
                flipped_outputs = model(torch.flip(images, dims=[-1]))

            losses = loss_function(
                outputs=outputs,
                labels=labels,
                epoch=epoch,
                nodata_masks=nodata,
                flipped_outputs=flipped_outputs,
            )
            total_loss = losses["total"]

        if scaler is not None and scaler.is_enabled():
            scaler.scale(total_loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                [
                    parameter
                    for parameter in model.parameters()
                    if parameter.requires_grad
                ],
                max_norm=cfg.grad_clip_norm,
            )
            scaler.step(optimizer)
            scaler.update()
        else:
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [
                    parameter
                    for parameter in model.parameters()
                    if parameter.requires_grad
                ],
                max_norm=cfg.grad_clip_norm,
            )
            optimizer.step()

        for key, value in losses.items():
            if torch.is_tensor(value):
                loss_sums[key] = loss_sums.get(key, 0.0) + float(
                    value.detach().item()
                )

        _update_token_diagnostics(
            token_acc,
            outputs,
            labels,
            positive_index,
            background_index,
            cfg,
        )
        effective_topk_sum += float(outputs["effective_topk"].item())
        local_count_sum += float(outputs["local_crop_count"].item())
        batch_count += 1

        progress.set_postfix(
            loss=f"{float(total_loss.detach().item()):.4f}",
            cls=f"{float(losses['classification'].detach().item()):.4f}",
        )

    scheduler.step()

    divisor = max(batch_count, 1)
    metrics = {
        f"train_{key}": value / divisor
        for key, value in loss_sums.items()
    }
    metrics.update(_finalize_token_diagnostics(token_acc, "train"))
    metrics["effective_topk"] = effective_topk_sum / divisor
    metrics["local_crop_count"] = local_count_sum / divisor
    metrics["lr"] = float(optimizer.param_groups[0]["lr"])
    return metrics


def _prepare_valid_mask(
    nodata_batch: torch.Tensor | None,
    sample_index: int,
    output_shape,
):
    if nodata_batch is None:
        return None
    valid = nodata_batch[sample_index].detach().cpu().numpy()
    if valid.ndim == 3:
        valid = valid[0]
    valid = valid > 0
    if valid.shape != output_shape:
        valid = cv2.resize(
            valid.astype(np.uint8),
            (output_shape[1], output_shape[0]),
            interpolation=cv2.INTER_NEAREST,
        ).astype(bool)
    return valid


def _resize_mask(mask: np.ndarray, output_shape):
    if mask.shape == output_shape:
        return mask.astype(np.uint8)
    return cv2.resize(
        mask.astype(np.uint8),
        (output_shape[1], output_shape[0]),
        interpolation=cv2.INTER_NEAREST,
    )


def _branch_cam_tensors(outputs, cfg):
    # primary 使用 final_cam，保持 V11 checkpoint 字段兼容。
    branches = {"primary": outputs["final_cam"]}
    if cfg.evaluate_branch_cams:
        branches.update(
            {
                "global": outputs["global_cam"],
                "local": outputs["local_cam"],
                "fused": outputs["fused_cam"],
            }
        )
    return branches


@torch.no_grad()
def validate(
    model,
    loader,
    criterion,
    device,
    cfg,
    positive_index: int,
    background_index: int,
    evaluate_pixels: bool,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
):
    model.eval()

    total_loss = 0.0
    batch_count = 0
    all_labels = []
    all_predictions = []
    all_probabilities = []

    token_acc = {
        "positive_top_sum": 0.0,
        "positive_bottom_sum": 0.0,
        "positive_gap_sum": 0.0,
        "positive_count": 0,
        "negative_top_sum": 0.0,
        "negative_count": 0,
    }

    pixel_accumulators: Dict[str, PixelAccumulator] = {
        "primary": PixelAccumulator()
    }
    response_accumulators: Dict[str, CamResponseAccumulator] = {
        "primary": CamResponseAccumulator()
    }
    if cfg.evaluate_branch_cams:
        for branch in ("global", "local", "fused"):
            pixel_accumulators[branch] = PixelAccumulator()
            response_accumulators[branch] = CamResponseAccumulator()

    effective_topk_sum = 0.0
    local_count_sum = 0.0

    for batch in tqdm(loader, desc="Validation", leave=False):
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        nodata = _to_device_nodata(batch, device)
        images = smooth_fill_nodata(images, nodata)

        with autocast_context(amp_enabled, amp_dtype, device):
            outputs = model(images)
            logits = outputs["image_logits"]
            loss = criterion(logits, labels)

        probabilities = torch.softmax(logits.float(), dim=1)
        predictions = logits.argmax(dim=1)

        total_loss += float(loss.item())
        batch_count += 1
        all_labels.append(labels.detach().cpu().numpy())
        all_predictions.append(predictions.detach().cpu().numpy())
        all_probabilities.append(
            probabilities[:, positive_index].detach().cpu().numpy()
        )

        _update_token_diagnostics(
            token_acc,
            outputs,
            labels,
            positive_index,
            background_index,
            cfg,
        )
        effective_topk_sum += float(outputs["effective_topk"].item())
        local_count_sum += float(outputs["local_crop_count"].item())

        if not evaluate_pixels:
            continue

        branch_arrays = {
            name: tensor.float().detach().cpu().numpy()
            for name, tensor in _branch_cam_tensors(outputs, cfg).items()
        }
        labels_np = labels.detach().cpu().numpy()
        predictions_np = predictions.detach().cpu().numpy()
        image_ids = batch["image_id"]

        for sample_index in range(labels_np.shape[0]):
            image_id = str(image_ids[sample_index])
            label = int(labels_np[sample_index])
            prediction = int(predictions_np[sample_index])

            reference_shape = branch_arrays["primary"][sample_index].shape
            valid_mask = _prepare_valid_mask(
                nodata,
                sample_index,
                reference_shape,
            )

            if label == positive_index:
                gt_mask = load_plm_mask(
                    cfg.resolved_pixel_label_dir,
                    image_id,
                )
                if gt_mask is None:
                    for accumulator in pixel_accumulators.values():
                        accumulator.missing_positive_masks += 1
                    continue
                gt_mask = _resize_mask(gt_mask, reference_shape)
                if gt_mask.sum() == 0:
                    for accumulator in pixel_accumulators.values():
                        accumulator.empty_positive_masks += 1
                    continue
            else:
                gt_mask = np.zeros(reference_shape, dtype=np.uint8)

            for branch_name, cams in branch_arrays.items():
                cam = cams[sample_index]
                if cam.shape != reference_shape:
                    cam = cv2.resize(
                        cam.astype(np.float32),
                        (reference_shape[1], reference_shape[0]),
                        interpolation=cv2.INTER_LINEAR,
                    )

                raw_mask = (
                    cam >= cfg.fixed_cam_threshold
                ).astype(np.uint8)
                gated_mask = (
                    raw_mask
                    if prediction == positive_index
                    else np.zeros_like(raw_mask)
                )
                gated_score = (
                    cam
                    if prediction == positive_index
                    else np.zeros_like(cam, dtype=np.float32)
                )

                update_pixel_accumulator(
                    accumulator=pixel_accumulators[branch_name],
                    raw_prediction=raw_mask,
                    gated_prediction=gated_mask,
                    raw_score=cam,
                    gated_score=gated_score,
                    gt_mask=gt_mask,
                    label=label,
                    positive_index=positive_index,
                    valid_mask=valid_mask,
                    min_component_area=cfg.component_min_area,
                    component_coverage_threshold=(
                        cfg.component_coverage_threshold
                    ),
                )
                update_cam_response_accumulator(
                    accumulator=response_accumulators[branch_name],
                    cam=cam,
                    label=label,
                    positive_index=positive_index,
                    valid_mask=valid_mask,
                    threshold=cfg.fixed_cam_threshold,
                )

    labels_array = np.concatenate(all_labels)
    predictions_array = np.concatenate(all_predictions)
    probabilities_array = np.concatenate(all_probabilities)

    metrics = classification_metrics(
        labels=labels_array,
        predictions=predictions_array,
        positive_probabilities=probabilities_array,
        mean_loss=total_loss / max(batch_count, 1),
    )
    metrics.update(_finalize_token_diagnostics(token_acc, "val"))
    metrics["effective_topk"] = effective_topk_sum / max(batch_count, 1)
    metrics["local_crop_count"] = local_count_sum / max(batch_count, 1)

    if evaluate_pixels:
        # 主分支维持 cam_* / gated_cam_* 命名，兼容 checkpoint 管理。
        primary_pixel = finalize_pixel_metrics(pixel_accumulators["primary"])
        primary_response = finalize_cam_response_metrics(
            response_accumulators["primary"]
        )
        metrics.update(primary_pixel)
        metrics.update(primary_response)

        if cfg.evaluate_branch_cams:
            for branch in ("global", "local", "fused"):
                branch_pixel = finalize_pixel_metrics(
                    pixel_accumulators[branch]
                )
                branch_response = finalize_cam_response_metrics(
                    response_accumulators[branch]
                )
                metrics.update(prefix_branch_metrics(branch_pixel, branch))
                metrics.update(prefix_response_metrics(branch_response, branch))

        metrics["pixel_evaluated"] = 1.0
        metrics["fixed_cam_threshold"] = float(cfg.fixed_cam_threshold)

        if cfg.pixel_require_all_positive_masks:
            missing = primary_pixel["pixel_val_missing_positive_masks"]
            empty = primary_pixel["pixel_val_empty_positive_masks"]
            if missing > 0 or empty > 0:
                raise RuntimeError(
                    "Pixel validation is incomplete: "
                    f"missing_positive_masks={int(missing)}, "
                    f"empty_positive_masks={int(empty)}"
                )
    else:
        metrics["pixel_evaluated"] = 0.0
        metrics["fixed_cam_threshold"] = float(cfg.fixed_cam_threshold)

    return metrics

