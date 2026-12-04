# -*- coding: utf-8 -*-
from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import clip
except ImportError:
    clip = None


def build_prompt_ensemble(
    class_names: Sequence[str],
    background_class: str,
    positive_templates: Sequence[str],
    negative_templates: Sequence[str],
    negative_target: str,
) -> Dict[str, List[str]]:
    result: Dict[str, List[str]] = {}
    for class_name in class_names:
        if class_name == background_class:
            prompts = [
                template.format(negative_target)
                for template in negative_templates
            ]
        else:
            prompts = [
                template.format(class_name)
                for template in positive_templates
            ]
        result[class_name] = prompts
    return result


@torch.no_grad()
def build_text_features(
    clip_model,
    class_names: Sequence[str],
    prompt_dict: Dict[str, Sequence[str]],
    device: torch.device,
) -> torch.Tensor:
    if clip is None:
        raise ImportError(
            "The project CLIP module is required to build text features."
        )

    features = []
    print("=" * 80)
    print("Prompt ensemble")
    print("=" * 80)
    for class_index, class_name in enumerate(class_names):
        prompts = list(prompt_dict[class_name])
        print(f"[{class_index}] {class_name}")
        for prompt in prompts:
            print(f"  - {prompt}")

        tokens = clip.tokenize(prompts, truncate=True).to(device)
        prompt_features = clip_model.encode_text(tokens)
        prompt_features = F.normalize(prompt_features.float(), dim=-1)
        class_feature = F.normalize(prompt_features.mean(dim=0), dim=0)
        features.append(class_feature)

    return torch.stack(features, dim=0)


def effective_topk(num_tokens: int, cfg) -> int:
    if cfg.topk_mode == "fixed":
        return min(num_tokens, max(1, int(cfg.topk_tokens)))
    if cfg.topk_mode == "ratio":
        k = int(round(num_tokens * float(cfg.topk_ratio)))
        return min(num_tokens, max(int(cfg.min_topk_tokens), k))
    raise ValueError(f"Unsupported topk_mode: {cfg.topk_mode}")


def classwise_topk_logits(
    token_scores: torch.Tensor,
    cfg,
) -> Tuple[torch.Tensor, int]:
    """
    token_scores: [B, N, C]
    每个类别独立选择自己的 strongest tokens。
    """
    num_tokens = token_scores.shape[1]
    k = effective_topk(num_tokens, cfg)
    values = torch.topk(
        token_scores,
        k=k,
        dim=1,
        largest=True,
    ).values
    return values.mean(dim=1), k


def classwise_dynamic_logits(
    token_scores: torch.Tensor,
    cfg,
) -> Tuple[torch.Tensor, int]:
    batch_size, num_tokens, num_classes = token_scores.shape
    min_k = max(1, int(round(num_tokens * cfg.dynamic_min_ratio)))
    max_k = max(min_k, int(round(num_tokens * cfg.dynamic_max_ratio)))

    pooled = []
    selected_counts = []
    for batch_index in range(batch_size):
        class_values = []
        for class_index in range(num_classes):
            scores = token_scores[batch_index, :, class_index]
            threshold = scores.mean() + cfg.dynamic_std_factor * scores.std()
            selected = torch.where(scores >= threshold)[0]
            if selected.numel() < min_k:
                selected = torch.topk(scores, min_k).indices
            elif selected.numel() > max_k:
                selected = torch.topk(scores, max_k).indices
            class_values.append(scores[selected].mean())
            selected_counts.append(int(selected.numel()))
        pooled.append(torch.stack(class_values))

    mean_count = int(round(sum(selected_counts) / max(len(selected_counts), 1)))
    return torch.stack(pooled, dim=0), mean_count


def pool_token_scores(
    token_scores: torch.Tensor,
    cfg,
) -> Tuple[torch.Tensor, int]:
    if cfg.pooling_mode == "classwise_topk":
        return classwise_topk_logits(token_scores, cfg)
    if cfg.pooling_mode == "dynamic":
        return classwise_dynamic_logits(token_scores, cfg)
    if cfg.pooling_mode == "mean":
        return token_scores.mean(dim=1), token_scores.shape[1]
    raise ValueError(f"Unsupported pooling_mode: {cfg.pooling_mode}")


def build_local_boxes(
    height: int,
    width: int,
    crop_size: int,
    layout: str,
) -> List[Tuple[int, int, int, int]]:
    crop_h = min(int(crop_size), int(height))
    crop_w = min(int(crop_size), int(width))

    max_y = max(0, height - crop_h)
    max_x = max(0, width - crop_w)
    center_y = max_y // 2
    center_x = max_x // 2

    if layout == "five":
        positions = [
            (0, 0),
            (0, max_x),
            (max_y, 0),
            (max_y, max_x),
            (center_y, center_x),
        ]
    elif layout == "nine":
        ys = sorted(set([0, center_y, max_y]))
        xs = sorted(set([0, center_x, max_x]))
        positions = [(y, x) for y in ys for x in xs]
    else:
        raise ValueError(f"Unsupported local_layout: {layout}")

    boxes = []
    seen = set()
    for y1, x1 in positions:
        box = (x1, y1, x1 + crop_w, y1 + crop_h)
        if box not in seen:
            seen.add(box)
            boxes.append(box)
    return boxes


def logmeanexp_pool(
    logits: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    """logits: [B, V, C]"""
    tau = max(float(temperature), 1e-4)
    count = logits.shape[1]
    return tau * (
        torch.logsumexp(logits / tau, dim=1) - math.log(max(count, 1))
    )


def normalize_weighted_sum(
    first: torch.Tensor,
    second: torch.Tensor,
    first_weight: float,
    second_weight: float,
) -> torch.Tensor:
    total = float(first_weight) + float(second_weight)
    if total <= 0:
        raise ValueError("Fusion weights must have a positive sum.")
    return (
        float(first_weight) * first
        + float(second_weight) * second
    ) / total


class CLIPTokenMILModel(nn.Module):
    """
    共享 CLIP-LoRA 编码器，同时输出：
      1. image_logits：全局 + 局部 MIL 分类；
      2. global_margin/global_cam：全局候选；
      3. local_margin/local_cam：局部核心；
      4. fused_margin/fused_cam：保留为融合诊断；
      5. final_cam：由 primary_cam_branch 显式选择。
    """

    def __init__(
        self,
        clip_model,
        text_features: torch.Tensor,
        background_index: int,
        positive_index: int,
        cfg,
    ):
        super().__init__()
        self.clip_model = clip_model
        self.register_buffer(
            "text_features",
            F.normalize(text_features.float(), dim=-1),
            persistent=True,
        )
        self.background_index = int(background_index)
        self.positive_index = int(positive_index)
        self.cfg = cfg

    def _extract_patch_tokens(self, images: torch.Tensor) -> torch.Tensor:
        height, width = images.shape[-2:]
        encoded = self.clip_model.encode_image(images, height, width)
        image_tokens = encoded[0] if isinstance(encoded, (tuple, list)) else encoded

        if image_tokens.ndim != 3:
            raise RuntimeError(
                "Expected token sequence from CLIP encode_image, "
                f"got shape={tuple(image_tokens.shape)}"
            )

        if image_tokens.shape[1] == images.shape[0]:
            sequence_first = image_tokens
        elif image_tokens.shape[0] == images.shape[0]:
            sequence_first = image_tokens.permute(1, 0, 2)
        else:
            raise RuntimeError(
                "Cannot infer token layout. "
                f"tokens={tuple(image_tokens.shape)}, batch={images.shape[0]}"
            )

        if self.cfg.encode_image_returns_pre_last_block:
            last_block = self.clip_model.visual.transformer.resblocks[
                self.clip_model.visual.transformer.layers - 1
            ]
            output = last_block(sequence_first)
            sequence_first = (
                output[0] if isinstance(output, (tuple, list)) else output
            )

        tokens = sequence_first.permute(1, 0, 2)
        tokens = self.clip_model.visual.ln_post(tokens)
        patch_tokens = tokens[:, 1:, :]

        if self.clip_model.visual.proj is not None:
            patch_tokens = patch_tokens @ self.clip_model.visual.proj
        return F.normalize(patch_tokens.float(), dim=-1)

    def _encode_in_chunks(self, views: torch.Tensor) -> torch.Tensor:
        chunks = []
        chunk_size = max(1, int(self.cfg.encode_chunk_size))
        for start in range(0, views.shape[0], chunk_size):
            chunks.append(
                self._extract_patch_tokens(views[start:start + chunk_size])
            )
        return torch.cat(chunks, dim=0)

    def _view_forward(self, views: torch.Tensor) -> Dict[str, torch.Tensor]:
        patch_tokens = self._encode_in_chunks(views)
        text = self.text_features.to(
            device=patch_tokens.device,
            dtype=patch_tokens.dtype,
        )
        token_scores = patch_tokens @ text.t()
        image_scores, k = pool_token_scores(token_scores, self.cfg)
        image_logits = self.clip_model.logit_scale.exp().float() * image_scores

        margin = (
            token_scores[:, :, self.positive_index]
            - token_scores[:, :, self.background_index]
        )
        token_count = margin.shape[1]
        side = int(round(math.sqrt(token_count)))
        if side * side != token_count:
            raise RuntimeError(
                f"Patch token count {token_count} cannot form a square grid."
            )

        token_margin = margin.reshape(-1, side, side)
        token_cam = torch.sigmoid(token_margin / self.cfg.cam_temperature)

        return {
            "patch_tokens": patch_tokens,
            "token_scores": token_scores,
            "image_logits": image_logits,
            "token_margin": token_margin,
            "token_cam": token_cam,
            "effective_topk": torch.tensor(float(k), device=views.device),
        }

    def _make_views(self, source_images: torch.Tensor):
        _, _, height, width = source_images.shape
        global_views = F.interpolate(
            source_images,
            size=(self.cfg.model_input_size, self.cfg.model_input_size),
            mode="bicubic",
            align_corners=False,
        )

        if not self.cfg.use_local_mil:
            return global_views, [], []

        boxes = build_local_boxes(
            height=height,
            width=width,
            crop_size=self.cfg.local_crop_size,
            layout=self.cfg.local_layout,
        )
        local_views = []
        for x1, y1, x2, y2 in boxes:
            crop = source_images[:, :, y1:y2, x1:x2]
            crop = F.interpolate(
                crop,
                size=(self.cfg.model_input_size, self.cfg.model_input_size),
                mode="bicubic",
                align_corners=False,
            )
            local_views.append(crop)
        return global_views, local_views, boxes

    @staticmethod
    def _pad_to_canvas(
        resized: torch.Tensor,
        box: Tuple[int, int, int, int],
        output_size: Tuple[int, int],
        fill_value: float,
    ) -> torch.Tensor:
        x1, y1, x2, y2 = box
        output_h, output_w = output_size
        padding = (
            x1,
            output_w - x2,
            y1,
            output_h - y2,
        )
        return F.pad(
            resized,
            padding,
            mode="constant",
            value=fill_value,
        )

    def _stitch_local_map(
        self,
        local_maps: torch.Tensor,
        boxes: Sequence[Tuple[int, int, int, int]],
        output_size: Tuple[int, int],
        merge_mode: str,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        local_maps: [B, V, h, w]
        返回：
          stitched_map: [B, H, W]
          coverage_mask: [B, H, W]，局部窗口覆盖为 1

        整个过程不使用对 canvas 切片的原位赋值，兼容 autograd 与 AMP。
        """
        if local_maps.ndim != 4:
            raise ValueError(
                f"local_maps must be [B, V, h, w], got {tuple(local_maps.shape)}"
            )

        batch_size, view_count = local_maps.shape[:2]
        output_h, output_w = output_size
        if view_count != len(boxes):
            raise ValueError(
                f"Map views ({view_count}) != boxes ({len(boxes)})."
            )

        if view_count == 0:
            zeros = local_maps.new_zeros((batch_size, output_h, output_w))
            return zeros, zeros

        padded_maps = []
        padded_masks = []

        for view_index, box in enumerate(boxes):
            x1, y1, x2, y2 = box
            if not (0 <= x1 < x2 <= output_w and 0 <= y1 < y2 <= output_h):
                raise ValueError(
                    f"Invalid local box {box} for output size {output_size}."
                )

            resized = F.interpolate(
                local_maps[:, view_index:view_index + 1],
                size=(y2 - y1, x2 - x1),
                mode="bilinear",
                align_corners=False,
            )
            mask = torch.ones_like(resized)

            if merge_mode == "mean":
                padded_maps.append(
                    self._pad_to_canvas(resized, box, output_size, 0.0)
                )
                padded_masks.append(
                    self._pad_to_canvas(mask, box, output_size, 0.0)
                )
            elif merge_mode == "max":
                minimum = torch.finfo(resized.dtype).min
                padded_maps.append(
                    self._pad_to_canvas(resized, box, output_size, minimum)
                )
                padded_masks.append(
                    self._pad_to_canvas(mask, box, output_size, 0.0)
                )
            else:
                raise ValueError(f"Unsupported local_map_merge: {merge_mode}")

        stacked_maps = torch.stack(padded_maps, dim=1)   # [B,V,1,H,W]
        stacked_masks = torch.stack(padded_masks, dim=1) # [B,V,1,H,W]
        coverage = stacked_masks.sum(dim=1) > 0

        if merge_mode == "mean":
            stitched = stacked_maps.sum(dim=1) / stacked_masks.sum(
                dim=1
            ).clamp_min(1.0)
        else:
            stitched = stacked_maps.max(dim=1).values
            stitched = torch.where(
                coverage,
                stitched,
                torch.zeros_like(stitched),
            )

        return stitched.squeeze(1), coverage.squeeze(1).to(stitched.dtype)

    def _fuse_cams(
        self,
        global_margin: torch.Tensor,
        local_margin: torch.Tensor,
        global_probability_cam: torch.Tensor,
        local_probability_cam: torch.Tensor,
        global_margin_cam: torch.Tensor,
        local_margin_cam: torch.Tensor,
        coverage: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        返回：fused_margin, fused_cam, selected_global_cam, selected_local_cam。

        D0/dual 使用 V11 的概率路径：token sigmoid 后再上采样/拼接。
        margin_mean/max 使用 V12 的 margin 路径：先上采样/拼接 margin，
        再融合并统一 sigmoid。这样 D0 能作为严格的 B3 对照。
        """
        mode = self.cfg.cam_fusion_mode
        covered = coverage > 0.5

        if mode == "probability_mean":
            selected_global_cam = global_probability_cam
            selected_local_cam = local_probability_cam
            combined_cam = normalize_weighted_sum(
                selected_global_cam,
                selected_local_cam,
                self.cfg.global_cam_weight,
                self.cfg.local_cam_weight,
            )
            fused_cam = torch.where(
                covered,
                combined_cam,
                selected_global_cam,
            )
            fused_margin = normalize_weighted_sum(
                global_margin,
                local_margin,
                self.cfg.global_cam_weight,
                self.cfg.local_cam_weight,
            )
            fused_margin = torch.where(covered, fused_margin, global_margin)

        elif mode == "margin_mean":
            selected_global_cam = global_margin_cam
            selected_local_cam = local_margin_cam
            combined_margin = normalize_weighted_sum(
                global_margin,
                local_margin,
                self.cfg.global_cam_weight,
                self.cfg.local_cam_weight,
            )
            fused_margin = torch.where(
                covered,
                combined_margin,
                global_margin,
            )
            fused_cam = torch.sigmoid(
                fused_margin / self.cfg.cam_temperature
            )

        elif mode == "margin_max":
            selected_global_cam = global_margin_cam
            selected_local_cam = local_margin_cam
            combined_margin = torch.maximum(global_margin, local_margin)
            fused_margin = torch.where(
                covered,
                combined_margin,
                global_margin,
            )
            fused_cam = torch.sigmoid(
                fused_margin / self.cfg.cam_temperature
            )

        elif mode == "dual":
            selected_global_cam = global_probability_cam
            selected_local_cam = local_probability_cam
            fused_margin = global_margin
            fused_cam = selected_global_cam

        else:
            raise ValueError(f"Unsupported cam_fusion_mode: {mode}")

        return (
            fused_margin,
            fused_cam.clamp(0.0, 1.0),
            selected_global_cam.clamp(0.0, 1.0),
            selected_local_cam.clamp(0.0, 1.0),
        )

    def forward(self, source_images: torch.Tensor) -> Dict[str, torch.Tensor]:
        batch_size, _, source_h, source_w = source_images.shape
        global_views, local_views, boxes = self._make_views(source_images)

        all_views = [global_views] + local_views
        merged_views = torch.cat(all_views, dim=0)
        view_outputs = self._view_forward(merged_views)

        view_count = len(all_views)

        def reshape_views(tensor: torch.Tensor) -> torch.Tensor:
            new_shape = (view_count, batch_size) + tuple(tensor.shape[1:])
            return tensor.reshape(new_shape).transpose(0, 1).contiguous()

        view_logits = reshape_views(view_outputs["image_logits"])
        view_margin = reshape_views(view_outputs["token_margin"])
        view_cam = reshape_views(view_outputs["token_cam"])
        view_patch_tokens = reshape_views(view_outputs["patch_tokens"])

        global_logits = view_logits[:, 0]
        global_margin = F.interpolate(
            view_margin[:, 0].unsqueeze(1),
            size=(source_h, source_w),
            mode="bilinear",
            align_corners=False,
        ).squeeze(1)
        # V11 路径：先在 token 网格 sigmoid，再上采样。
        global_probability_cam = F.interpolate(
            view_cam[:, 0].unsqueeze(1),
            size=(source_h, source_w),
            mode="bilinear",
            align_corners=False,
        ).squeeze(1)
        # V12 margin 路径：先上采样 margin，再 sigmoid。
        global_margin_cam = torch.sigmoid(
            global_margin / self.cfg.cam_temperature
        )

        if self.cfg.use_local_mil:
            local_logits = view_logits[:, 1:]
            if self.cfg.local_mil_pool == "logmeanexp":
                local_bag_logits = logmeanexp_pool(
                    local_logits,
                    self.cfg.local_mil_temperature,
                )
            elif self.cfg.local_mil_pool == "max":
                local_bag_logits = local_logits.max(dim=1).values
            elif self.cfg.local_mil_pool == "mean":
                local_bag_logits = local_logits.mean(dim=1)
            else:
                raise ValueError(
                    f"Unsupported local_mil_pool: {self.cfg.local_mil_pool}"
                )

            image_logits = normalize_weighted_sum(
                global_logits,
                local_bag_logits,
                self.cfg.global_logit_weight,
                self.cfg.local_logit_weight,
            )

            local_margin, coverage = self._stitch_local_map(
                view_margin[:, 1:],
                boxes,
                output_size=(source_h, source_w),
                merge_mode=self.cfg.local_map_merge,
            )
            local_probability_cam, probability_coverage = self._stitch_local_map(
                view_cam[:, 1:],
                boxes,
                output_size=(source_h, source_w),
                merge_mode=self.cfg.local_map_merge,
            )
            coverage = torch.maximum(coverage, probability_coverage)
            local_margin_cam = torch.sigmoid(
                local_margin / self.cfg.cam_temperature
            )
            local_margin_cam = torch.where(
                coverage > 0.5,
                local_margin_cam,
                torch.zeros_like(local_margin_cam),
            )
            local_probability_cam = torch.where(
                coverage > 0.5,
                local_probability_cam,
                torch.zeros_like(local_probability_cam),
            )

            (
                fused_margin,
                fused_cam,
                global_cam,
                local_cam,
            ) = self._fuse_cams(
                global_margin=global_margin,
                local_margin=local_margin,
                global_probability_cam=global_probability_cam,
                local_probability_cam=local_probability_cam,
                global_margin_cam=global_margin_cam,
                local_margin_cam=local_margin_cam,
                coverage=coverage,
            )
        else:
            local_logits = view_logits[:, :0]
            local_bag_logits = global_logits
            image_logits = global_logits
            local_margin = global_margin
            global_cam = global_probability_cam
            local_cam = global_probability_cam
            coverage = torch.ones_like(global_probability_cam)
            fused_margin = global_margin
            fused_cam = global_probability_cam

        primary_branch = str(getattr(self.cfg, "primary_cam_branch", "fused")).lower()
        if primary_branch == "local":
            if not self.cfg.use_local_mil:
                raise ValueError(
                    "primary_cam_branch='local' requires use_local_mil=True."
                )
            final_cam = local_cam
        elif primary_branch == "global":
            final_cam = global_cam
        elif primary_branch == "fused":
            final_cam = fused_cam
        else:
            raise ValueError(
                "Unsupported primary_cam_branch: "
                f"{self.cfg.primary_cam_branch}. Expected local/global/fused."
            )

        return {
            "image_logits": image_logits,
            "global_logits": global_logits,
            "local_logits": local_logits,
            "local_bag_logits": local_bag_logits,
            "view_logits": view_logits,
            "view_margin": view_margin,
            "view_cam": view_cam,
            "view_patch_tokens": view_patch_tokens,
            "global_margin": global_margin,
            "local_margin": local_margin,
            "fused_margin": fused_margin,
            "global_probability_cam": global_probability_cam.clamp(0.0, 1.0),
            "global_margin_cam": global_margin_cam.clamp(0.0, 1.0),
            "global_cam": global_cam.clamp(0.0, 1.0),
            "local_cam": local_cam.clamp(0.0, 1.0),
            "stitched_local_cam": local_cam.clamp(0.0, 1.0),
            "fused_cam": fused_cam.clamp(0.0, 1.0),
            "final_cam": final_cam.clamp(0.0, 1.0),
            "local_coverage_mask": coverage,
            "local_boxes": boxes,
            "effective_topk": view_outputs["effective_topk"],
            "local_crop_count": torch.tensor(
                float(max(0, view_count - 1)),
                device=source_images.device,
            ),
        }

