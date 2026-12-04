# -*- coding: utf-8 -*-

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import SegformerForSemanticSegmentation


class ENHPyramidBranch(nn.Module):
    def __init__(self):
        super().__init__()

        self.stage1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=7, stride=4, padding=3),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )

        self.stage2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )

        self.stage3 = nn.Sequential(
            nn.Conv2d(64, 160, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(160),
            nn.ReLU(inplace=True),
        )

        self.stage4 = nn.Sequential(
            nn.Conv2d(160, 256, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        f1 = self.stage1(x)
        f2 = self.stage2(f1)
        f3 = self.stage3(f2)
        f4 = self.stage4(f3)

        return [f1, f2, f3, f4]


class GatedFusion(nn.Module):
    def __init__(self, channels):
        super().__init__()

        self.enh_proj = nn.Conv2d(
            channels,
            channels,
            kernel_size=1,
        )

        self.gate = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, rgb_feat, enh_feat):
        if enh_feat.shape[-2:] != rgb_feat.shape[-2:]:
            enh_feat = F.interpolate(
                enh_feat,
                size=rgb_feat.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

        enh_feat = self.enh_proj(enh_feat)

        gate = self.gate(
            torch.cat([rgb_feat, enh_feat], dim=1)
        )

        fused = rgb_feat + gate * enh_feat

        return fused


class SegFormerDualENH(nn.Module):
    def __init__(
        self,
        pretrained_model,
        num_classes=2,
        ignore_index=255,
    ):
        super().__init__()

        self.segformer = SegformerForSemanticSegmentation.from_pretrained(
            pretrained_model,
            num_labels=num_classes,
            ignore_mismatched_sizes=True,
        )

        self.segformer.config.num_labels = num_classes
        self.segformer.config.semantic_loss_ignore_index = ignore_index

        self.enh_branch = ENHPyramidBranch()

        self.fusions = nn.ModuleList([
            GatedFusion(32),
            GatedFusion(64),
            GatedFusion(160),
            GatedFusion(256),
        ])

    def forward(self, pixel_values, enh):
        outputs = self.segformer.segformer(
            pixel_values=pixel_values,
            output_hidden_states=True,
            return_dict=True,
        )

        rgb_hidden_states = list(outputs.hidden_states)
        enh_hidden_states = self.enh_branch(enh)

        fused_hidden_states = []

        for rgb_feat, enh_feat, fusion in zip(
            rgb_hidden_states,
            enh_hidden_states,
            self.fusions,
        ):
            fused_feat = fusion(rgb_feat, enh_feat)
            fused_hidden_states.append(fused_feat)

        logits = self.segformer.decode_head(fused_hidden_states)

        return logits