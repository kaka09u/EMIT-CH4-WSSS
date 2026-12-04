# -*- coding: utf-8 -*-
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Dict, List


@dataclass
class Config:
    """Stable Global-Local CLIP-LoRA V16 configuration.

    Training gradients use image-level labels only. PLM masks are used only
    for validation diagnostics, checkpoint selection, and CAM-collapse early
    stopping. They are never used in a pixel loss or backward pass.
    """

    # Data / output
    experiment_name: str = "V16_B_pairwise_w0001"
    data_root: str = (
        "/media/rs/49a93377-182f-4131-a179-db7eba797954/"
        "LY/data/128/128_dataset/dataset_copy_weak"
    )
    enh_original_root: str = (
        "/media/rs/49a93377-182f-4131-a179-db7eba797954/"
        "LY/data/128/128/all/images"
    )
    output_root: str = (
        "/media/rs/49a93377-182f-4131-a179-db7eba797954/"
        "LY/data/128/output/clip_lora_stable_v16"
    )
    train_split: str = "train"
    val_split: str = "val"
    pixel_label_dir: str = ""

    background_class: str = "background"
    positive_class: str = "methane plume"
    negative_target: str = "methane plume"

    source_size: int = 128
    model_input_size: int = 224

    # CLIP / LoRA
    model_name: str = "ViT-B/16"
    encode_image_returns_pre_last_block: bool = True
    lora_r: int = 4
    lora_alpha: int = 8
    lora_dropout: float = 0.05
    lora_target_layers: tuple = (8, 9, 10, 11)
    lora_target_modules: tuple = ("attn.out",)
    train_logit_scale: bool = False

    # Optimization
    seed: int = 42
    deterministic: bool = True
    epochs: int = 15
    batch_size: int = 8
    num_workers: int = 8
    lr: float = 1e-4
    weight_decay: float = 1e-4
    warmup_epochs: int = 2
    min_lr_ratio: float = 0.01
    grad_clip_norm: float = 1.0
    use_amp: bool = True
    prefer_bf16: bool = True
    label_smoothing: float = 0.0

    # Sampling
    use_balanced_low_sampler: bool = True
    low_concentration_percentile: float = 40.0
    low_concentration_stat_key: str = "p90"
    low_positive_relative_weight: float = 2.0
    sampler_cache: bool = True

    # Image-level pooling
    pooling_mode: str = "classwise_topk"
    topk_mode: str = "ratio"
    topk_tokens: int = 4
    topk_ratio: float = 0.05
    min_topk_tokens: int = 2
    dynamic_min_ratio: float = 0.05
    dynamic_max_ratio: float = 0.25
    dynamic_std_factor: float = 0.5

    # Global-local MIL
    use_local_mil: bool = True
    local_crop_size: int = 80
    local_layout: str = "nine"
    local_mil_pool: str = "logmeanexp"
    local_mil_temperature: float = 0.2
    global_logit_weight: float = 0.4
    local_logit_weight: float = 0.6

    cam_fusion_mode: str = "probability_mean"
    global_cam_weight: float = 0.3
    local_cam_weight: float = 0.7
    local_map_merge: str = "mean"
    encode_chunk_size: int = 48

    # V16 selects weights by Local CAM. Global and Fused remain diagnostics
    # and are still saved for pseudo-label refinement.
    primary_cam_branch: str = "local"
    joint_metric_branch: str = "local"
    evaluate_branch_cams: bool = True
    save_branch_checkpoints: bool = True

    # Token CAM and image-level losses
    cam_temperature: float = 0.10

    use_negative_token_loss: bool = True
    negative_token_weight: float = 0.02
    negative_topk_ratio: float = 0.10

    use_positive_token_separation: bool = True
    # bounded_pairwise | legacy_absolute
    positive_separation_mode: str = "bounded_pairwise"
    positive_token_weight: float = 0.001
    positive_top_ratio: float = 0.10
    positive_bottom_ratio: float = 0.10
    # Used by bounded_pairwise.
    positive_pairwise_margin: float = 0.25
    # Retained only for the legacy control.
    positive_foreground_margin: float = 0.50
    positive_background_margin: float = -0.50
    positive_separation_margin: float = 1.00

    use_area_loss: bool = False
    area_loss_weight: float = 0.0
    max_positive_area_ratio: float = 0.20
    use_tv_loss: bool = False
    tv_loss_weight: float = 0.0
    use_nodata_loss: bool = True
    nodata_loss_weight: float = 0.01
    use_equivariance_loss: bool = False
    equivariance_loss_weight: float = 0.0
    use_ptc_loss: bool = False
    ptc_loss_weight: float = 0.10
    ptc_fg_ratio: float = 0.20
    ptc_bg_ratio: float = 0.30

    auxiliary_warmup_epochs: int = 6
    auxiliary_ramp_epochs: int = 8

    # Validation / checkpoint selection
    use_pixel_validation: bool = True
    fixed_cam_threshold: float = 0.60
    pixel_val_interval: int = 1
    pixel_require_all_positive_masks: bool = True
    component_min_area: int = 1
    component_coverage_threshold: float = 0.10

    cls_f1_tolerance: float = 0.0006
    gate_min_specificity: float = 0.97
    joint_cls_tolerance: float = 0.01
    joint_max_negative_fp_ratio: float = 0.01
    joint_max_negative_any_fp_rate: float = 0.05

    # CAM-collapse protection. It only changes when training stops; it does
    # not add pixel supervision to the gradient path.
    use_cam_early_stop: bool = True
    cam_early_stop_min_epoch: int = 7
    cam_early_stop_patience: int = 2
    cam_early_stop_auprc_retention: float = 0.75
    cam_early_stop_dice_retention: float = 0.50
    cam_early_stop_cls_tolerance: float = 0.01

    save_pixel_candidates: bool = True
    save_resume_every: int = 1
    keep_top_k: int = 3

    positive_templates: tuple = (
        "an EMIT methane enhancement image containing {}",
        "a hyperspectral methane enhancement image showing {}",
        "a remote sensing enhancement image containing {}",
        "a localized atmospheric {}",
        "an elongated atmospheric {}",
        "a diffuse low concentration {}",
        "a discontinuous {} complex",
        "a weak {}",
        "a faint {}",
    )
    negative_templates: tuple = (
        "an EMIT methane enhancement image without {}",
        "a background methane enhancement image",
        "a non-plume enhancement image",
        "an enhancement image containing surface artifacts",
        "an enhancement image containing striping noise",
        "an enhancement image containing isolated retrieval anomalies",
        "an enhancement image containing sensor noise",
    )

    @property
    def output_dir(self) -> Path:
        return Path(self.output_root) / self.experiment_name / f"seed_{self.seed}"

    @property
    def resolved_pixel_label_dir(self) -> Path:
        if self.pixel_label_dir:
            return Path(self.pixel_label_dir)
        return Path(self.data_root) / "SegmentationClass"

    def to_dict(self) -> dict:
        result = asdict(self)
        result["output_dir"] = str(self.output_dir)
        result["resolved_pixel_label_dir"] = str(self.resolved_pixel_label_dir)
        return result


def _preset(base: Config, name: str, **kwargs) -> Config:
    return replace(base, experiment_name=name, **kwargs)


def build_experiments(base: Config | None = None) -> Dict[str, Config]:
    """Focused V16 causal ablations.

    V16_A determines whether positive-token separation is responsible for
    collapse. V16_B tests bounded pairwise separation. V16_C preserves the
    V14 Bottom-25 absolute-margin loss as the strict control.
    """
    base = base or Config()
    common = dict(
        model_input_size=224,
        batch_size=8,
        topk_mode="ratio",
        topk_ratio=0.05,
        use_local_mil=True,
        local_crop_size=80,
        local_layout="nine",
        local_mil_pool="logmeanexp",
        local_mil_temperature=0.2,
        global_logit_weight=0.4,
        local_logit_weight=0.6,
        cam_fusion_mode="probability_mean",
        global_cam_weight=0.3,
        local_cam_weight=0.7,
        local_map_merge="mean",
        encode_chunk_size=48,
        primary_cam_branch="local",
        joint_metric_branch="local",
        use_negative_token_loss=True,
        negative_token_weight=0.02,
        use_nodata_loss=True,
        nodata_loss_weight=0.01,
        use_area_loss=False,
        use_tv_loss=False,
        use_equivariance_loss=False,
        use_ptc_loss=False,
        joint_cls_tolerance=0.01,
        use_cam_early_stop=True,
    )

    exps: Dict[str, Config] = {}

    exps["V16_A_no_possep"] = _preset(
        base,
        "V16_A_no_possep",
        use_positive_token_separation=False,
        positive_token_weight=0.0,
        auxiliary_warmup_epochs=6,
        auxiliary_ramp_epochs=8,
        **common,
    )

    exps["V16_B_pairwise_w0001"] = _preset(
        base,
        "V16_B_pairwise_w0001",
        use_positive_token_separation=True,
        positive_separation_mode="bounded_pairwise",
        positive_token_weight=0.001,
        positive_top_ratio=0.10,
        positive_bottom_ratio=0.10,
        positive_pairwise_margin=0.25,
        auxiliary_warmup_epochs=6,
        auxiliary_ramp_epochs=8,
        **common,
    )

    exps["V16_B_pairwise_w0002"] = _preset(
        base,
        "V16_B_pairwise_w0002",
        use_positive_token_separation=True,
        positive_separation_mode="bounded_pairwise",
        positive_token_weight=0.002,
        positive_top_ratio=0.10,
        positive_bottom_ratio=0.10,
        positive_pairwise_margin=0.25,
        auxiliary_warmup_epochs=6,
        auxiliary_ramp_epochs=8,
        **common,
    )

    exps["V16_B_pairwise_m050"] = _preset(
        base,
        "V16_B_pairwise_m050",
        use_positive_token_separation=True,
        positive_separation_mode="bounded_pairwise",
        positive_token_weight=0.001,
        positive_top_ratio=0.10,
        positive_bottom_ratio=0.10,
        positive_pairwise_margin=0.50,
        auxiliary_warmup_epochs=6,
        auxiliary_ramp_epochs=8,
        **common,
    )

    exps["V16_C_legacy_bottom25"] = _preset(
        base,
        "V16_C_legacy_bottom25",
        use_positive_token_separation=True,
        positive_separation_mode="legacy_absolute",
        positive_token_weight=0.005,
        positive_top_ratio=0.10,
        positive_bottom_ratio=0.25,
        positive_foreground_margin=0.50,
        positive_background_margin=-0.50,
        positive_separation_margin=1.00,
        auxiliary_warmup_epochs=4,
        auxiliary_ramp_epochs=6,
        **common,
    )

    return exps


EXPERIMENT_GROUPS: Dict[str, List[str]] = {
    "v16_screen": [
        "V16_A_no_possep",
        "V16_B_pairwise_w0001",
        "V16_B_pairwise_w0002",
    ],
    "v16_pairwise_ablation": [
        "V16_B_pairwise_w0001",
        "V16_B_pairwise_w0002",
        "V16_B_pairwise_m050",
    ],
    "v16_core_with_control": [
        "V16_A_no_possep",
        "V16_B_pairwise_w0001",
        "V16_C_legacy_bottom25",
    ],
    "v16_final_multiseed": [
        "V16_A_no_possep",
        "V16_B_pairwise_w0001",
    ],
    "v16_pairwise_final": [
        "V16_B_pairwise_w0001",
    ],
}


def get_group(name: str, experiments: Dict[str, Config]) -> List[str]:
    if name == "all":
        return list(experiments.keys())
    if name not in EXPERIMENT_GROUPS:
        raise KeyError(f"Unknown group: {name}")
    return EXPERIMENT_GROUPS[name]
