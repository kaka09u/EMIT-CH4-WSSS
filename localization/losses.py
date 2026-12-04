# -*- coding: utf-8 -*-
from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


def auxiliary_scale(epoch: int, warmup_epochs: int, ramp_epochs: int) -> float:
    if epoch <= warmup_epochs:
        return 0.0
    if ramp_epochs <= 0:
        return 1.0
    progress = (epoch - warmup_epochs) / float(ramp_epochs)
    return float(max(0.0, min(1.0, progress)))


def select_positive_view_margin(
    outputs: Dict[str, torch.Tensor],
    labels: torch.Tensor,
    positive_index: int,
) -> torch.Tensor:
    """
    Select one view per positive image using the highest positive-class image
    logit. Local crops are never assigned independent positive labels.
    """
    view_logits = outputs["view_logits"]       # [B, V, C]
    view_margin = outputs["view_margin"]       # [B, V, h, w]
    positive_scores = view_logits[:, :, positive_index]
    best_view = positive_scores.argmax(dim=1)

    batch_index = torch.arange(
        labels.shape[0],
        device=labels.device,
    )
    selected = view_margin[batch_index, best_view]
    return selected


def negative_token_suppression_loss(
    outputs: Dict[str, torch.Tensor],
    labels: torch.Tensor,
    background_index: int,
    topk_ratio: float,
) -> torch.Tensor:
    """
    Suppress plume-background margins over all global/local views of known
    negative images. Uses raw margins, not per-image min-max normalized CAMs.
    """
    negative = labels == background_index
    if not negative.any():
        return outputs["view_margin"].sum() * 0.0

    margins = outputs["view_margin"][negative].flatten(1)
    mean_loss = F.softplus(margins).mean()
    k = max(1, int(round(margins.shape[1] * topk_ratio)))
    strongest = torch.topk(margins, k=k, dim=1, largest=True).values
    topk_loss = F.softplus(strongest).mean()
    return mean_loss + 0.5 * topk_loss


def _positive_top_bottom_means(
    outputs: Dict[str, torch.Tensor],
    labels: torch.Tensor,
    positive_index: int,
    top_ratio: float,
    bottom_ratio: float,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Return per-image top/bottom means from the selected positive view.

    The top/bottom index sets are determined from detached margins. Gradients
    flow only through the selected values, not through the discrete ranking.
    """
    positive = labels == positive_index
    if not positive.any():
        return None

    selected = select_positive_view_margin(
        outputs,
        labels,
        positive_index,
    )[positive].flatten(1)

    token_count = selected.shape[1]
    top_k = max(1, int(round(token_count * float(top_ratio))))
    bottom_k = max(1, int(round(token_count * float(bottom_ratio))))
    top_k = min(top_k, token_count)
    bottom_k = min(bottom_k, token_count)

    with torch.no_grad():
        order = torch.argsort(selected.detach(), dim=1)
        bottom_indices = order[:, :bottom_k]
        top_indices = order[:, -top_k:]

    top_values = torch.gather(selected, 1, top_indices)
    bottom_values = torch.gather(selected, 1, bottom_indices)
    return top_values.mean(dim=1), bottom_values.mean(dim=1)


def bounded_pairwise_token_separation_loss(
    outputs: Dict[str, torch.Tensor],
    labels: torch.Tensor,
    positive_index: int,
    top_ratio: float,
    bottom_ratio: float,
    margin: float,
) -> torch.Tensor:
    """Finite ranking loss.

    Once top_mean - bottom_mean reaches ``margin``, the loss becomes zero.
    Unlike the V14 absolute-margin loss, it does not keep pushing bottom tokens
    toward a fixed negative value after sufficient separation is achieved.
    """
    result = _positive_top_bottom_means(
        outputs=outputs,
        labels=labels,
        positive_index=positive_index,
        top_ratio=top_ratio,
        bottom_ratio=bottom_ratio,
    )
    if result is None:
        return outputs["view_margin"].sum() * 0.0
    top_mean, bottom_mean = result
    return F.relu(float(margin) - (top_mean - bottom_mean)).mean()


def legacy_absolute_token_separation_loss(
    outputs: Dict[str, torch.Tensor],
    labels: torch.Tensor,
    positive_index: int,
    top_ratio: float,
    bottom_ratio: float,
    foreground_margin: float,
    background_margin: float,
    separation_margin: float,
) -> torch.Tensor:
    """V14 control: absolute foreground/background margins plus gap margin."""
    result = _positive_top_bottom_means(
        outputs=outputs,
        labels=labels,
        positive_index=positive_index,
        top_ratio=top_ratio,
        bottom_ratio=bottom_ratio,
    )
    if result is None:
        return outputs["view_margin"].sum() * 0.0
    top_mean, bottom_mean = result

    foreground_loss = F.relu(float(foreground_margin) - top_mean).mean()
    background_loss = F.relu(bottom_mean - float(background_margin)).mean()
    separation_loss = F.relu(
        float(separation_margin) - (top_mean - bottom_mean)
    ).mean()
    return foreground_loss + background_loss + separation_loss


def positive_area_upper_bound_loss(
    final_cam: torch.Tensor,
    labels: torch.Tensor,
    positive_index: int,
    max_area_ratio: float,
) -> torch.Tensor:
    """
    Hinge area prior. It only penalizes overly broad positive CAMs and does not
    force every plume to occupy one exact area.
    """
    positive = labels == positive_index
    if not positive.any():
        return final_cam.sum() * 0.0
    areas = final_cam[positive].mean(dim=(1, 2))
    return F.relu(areas - max_area_ratio).mean()


def total_variation_loss(cam: torch.Tensor) -> torch.Tensor:
    loss_h = torch.abs(cam[:, 1:, :] - cam[:, :-1, :]).mean()
    loss_w = torch.abs(cam[:, :, 1:] - cam[:, :, :-1]).mean()
    return loss_h + loss_w


def nodata_suppression_loss(
    final_cam: torch.Tensor,
    nodata_masks: torch.Tensor | None,
) -> torch.Tensor:
    if nodata_masks is None:
        return final_cam.sum() * 0.0
    valid = nodata_masks.float()
    if valid.ndim == 4:
        valid = valid.squeeze(1)
    if valid.shape[-2:] != final_cam.shape[-2:]:
        valid = F.interpolate(
            valid.unsqueeze(1),
            size=final_cam.shape[-2:],
            mode="nearest",
        ).squeeze(1)
    invalid = 1.0 - valid
    if invalid.sum() < 1:
        return final_cam.sum() * 0.0
    return (final_cam * invalid).sum() / invalid.sum().clamp_min(1.0)


def equivariance_loss(
    original_cam: torch.Tensor,
    flipped_back_cam: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    difference = F.smooth_l1_loss(
        original_cam,
        flipped_back_cam,
        reduction="none",
    )
    if valid_mask is None:
        return difference.mean()
    valid = valid_mask.float()
    if valid.ndim == 4:
        valid = valid.squeeze(1)
    if valid.shape[-2:] != difference.shape[-2:]:
        valid = F.interpolate(
            valid.unsqueeze(1),
            size=difference.shape[-2:],
            mode="nearest",
        ).squeeze(1)
    return (difference * valid).sum() / valid.sum().clamp_min(1.0)


class ImageLevelWSSSLoss(nn.Module):
    def __init__(
        self,
        cfg,
        background_index: int,
        positive_index: int,
    ):
        super().__init__()
        self.cfg = cfg
        self.background_index = int(background_index)
        self.positive_index = int(positive_index)
        self.classification = nn.CrossEntropyLoss(
            label_smoothing=float(cfg.label_smoothing)
        )

        self.has_ptc = False
        self.build_ptc_relation_mask = None
        self.masked_ptc_loss = None
        if cfg.use_ptc_loss:
            try:
                from utils.ptc_loss import (
                    build_ptc_relation_mask,
                    masked_ptc_loss,
                )
                self.build_ptc_relation_mask = build_ptc_relation_mask
                self.masked_ptc_loss = masked_ptc_loss
                self.has_ptc = True
            except Exception as exc:
                raise ImportError(
                    "use_ptc_loss=True, but utils.ptc_loss could not be loaded."
                ) from exc

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        labels: torch.Tensor,
        epoch: int,
        nodata_masks: torch.Tensor | None = None,
        flipped_outputs: Dict[str, torch.Tensor] | None = None,
    ) -> Dict[str, torch.Tensor]:
        zero = outputs["image_logits"].sum() * 0.0
        cls = self.classification(outputs["image_logits"], labels)

        negative = zero
        if self.cfg.use_negative_token_loss:
            negative = negative_token_suppression_loss(
                outputs=outputs,
                labels=labels,
                background_index=self.background_index,
                topk_ratio=self.cfg.negative_topk_ratio,
            )

        positive = zero
        if self.cfg.use_positive_token_separation:
            mode = str(self.cfg.positive_separation_mode).lower()
            if mode == "bounded_pairwise":
                positive = bounded_pairwise_token_separation_loss(
                    outputs=outputs,
                    labels=labels,
                    positive_index=self.positive_index,
                    top_ratio=self.cfg.positive_top_ratio,
                    bottom_ratio=self.cfg.positive_bottom_ratio,
                    margin=self.cfg.positive_pairwise_margin,
                )
            elif mode == "legacy_absolute":
                positive = legacy_absolute_token_separation_loss(
                    outputs=outputs,
                    labels=labels,
                    positive_index=self.positive_index,
                    top_ratio=self.cfg.positive_top_ratio,
                    bottom_ratio=self.cfg.positive_bottom_ratio,
                    foreground_margin=self.cfg.positive_foreground_margin,
                    background_margin=self.cfg.positive_background_margin,
                    separation_margin=self.cfg.positive_separation_margin,
                )
            else:
                raise ValueError(
                    "positive_separation_mode must be "
                    "'bounded_pairwise' or 'legacy_absolute', got "
                    f"{self.cfg.positive_separation_mode!r}."
                )

        area = zero
        if self.cfg.use_area_loss:
            area = positive_area_upper_bound_loss(
                final_cam=outputs["final_cam"],
                labels=labels,
                positive_index=self.positive_index,
                max_area_ratio=self.cfg.max_positive_area_ratio,
            )

        tv = zero
        if self.cfg.use_tv_loss:
            tv = total_variation_loss(outputs["final_cam"])

        nodata = zero
        if self.cfg.use_nodata_loss:
            nodata = nodata_suppression_loss(
                outputs["final_cam"],
                nodata_masks,
            )

        equivariance = zero
        if self.cfg.use_equivariance_loss:
            if flipped_outputs is None:
                raise RuntimeError(
                    "Equivariance loss is enabled but flipped_outputs is None."
                )
            flipped_back = torch.flip(
                flipped_outputs["final_cam"],
                dims=[-1],
            )
            equivariance = globals()["equivariance_loss"](
                outputs["final_cam"],
                flipped_back,
                nodata_masks,
            )

        ptc = zero
        if self.has_ptc:
            # PTC is intentionally applied only to the global view.
            global_cam = outputs["view_cam"][:, 0].detach().unsqueeze(1)
            global_tokens = outputs["view_patch_tokens"][:, 0]
            relation_mask = self.build_ptc_relation_mask(
                token_cam=global_cam,
                labels=labels,
                positive_index=self.positive_index,
                fg_ratio=self.cfg.ptc_fg_ratio,
                bg_ratio=self.cfg.ptc_bg_ratio,
            )
            ptc = self.masked_ptc_loss(
                patch_tokens=global_tokens,
                relation_mask=relation_mask,
            )

        scale = auxiliary_scale(
            epoch,
            self.cfg.auxiliary_warmup_epochs,
            self.cfg.auxiliary_ramp_epochs,
        )

        weighted_negative = self.cfg.negative_token_weight * negative
        weighted_positive = (
            scale * self.cfg.positive_token_weight * positive
        )
        weighted_area = scale * self.cfg.area_loss_weight * area
        weighted_tv = scale * self.cfg.tv_loss_weight * tv
        weighted_nodata = self.cfg.nodata_loss_weight * nodata
        weighted_equivariance = (
            scale * self.cfg.equivariance_loss_weight * equivariance
        )
        weighted_ptc = scale * self.cfg.ptc_loss_weight * ptc

        total = (
            cls
            + weighted_negative
            + weighted_positive
            + weighted_area
            + weighted_tv
            + weighted_nodata
            + weighted_equivariance
            + weighted_ptc
        )

        return {
            "total": total,
            "classification": cls,
            "negative": negative,
            "positive_separation": positive,
            "area": area,
            "tv": tv,
            "nodata": nodata,
            "equivariance": equivariance,
            "ptc": ptc,
            "weighted_negative": weighted_negative,
            "weighted_positive_separation": weighted_positive,
            "weighted_area": weighted_area,
            "weighted_tv": weighted_tv,
            "weighted_nodata": weighted_nodata,
            "weighted_equivariance": weighted_equivariance,
            "weighted_ptc": weighted_ptc,
            "auxiliary_scale": torch.tensor(
                scale,
                device=labels.device,
                dtype=cls.dtype,
            ),
        }

