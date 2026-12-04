# -*- coding: utf-8 -*-
"""
CLIP-LoRA local-CAM stability V16.

Protocol:
1. Training gradients use image-level labels only.
2. PLM masks are validation-only.
3. Same 128×128 source coverage; 224 is only the CLIP tensor resolution.
4. Fixed CAM threshold, no per-epoch threshold search.
5. Uses Local CAM as the primary localization branch.
6. Tests whether positive-token separation strength/schedule causes late CAM collapse.
7. Reports threshold-independent per-image pixel AUPRC.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import traceback
from dataclasses import replace
from pathlib import Path
from typing import List, Sequence

import torch
import torch.nn as nn

from localization.checkpoints import (
    CheckpointManager,
    restore_rng_state,
)
from localization.config import (
    Config,
    EXPERIMENT_GROUPS,
    build_experiments,
    get_group,
)
from localization.data import build_datasets_and_loaders, resolve_classes
from localization.engine import (
    build_optimizer,
    build_scheduler,
    get_amp_settings,
    seed_everything,
    train_one_epoch,
    validate,
)
from localization.losses import ImageLevelWSSSLoss
from localization.model import (
    CLIPTokenMILModel,
    build_prompt_ensemble,
    build_text_features,
)
from localization.utils import (
    FlexibleCSVLogger,
    build_summary_writer,
    experiment_complete,
    format_metrics,
    plot_history,
    summarize_runs,
    write_json,
)


def parse_seed_list(value: str | None, fallback: int) -> List[int]:
    if value is None or not value.strip():
        return [int(fallback)]
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def apply_cli_overrides(cfg: Config, args) -> Config:
    updates = {}
    for arg_name, cfg_name in [
        ("data_root", "data_root"),
        ("enh_root", "enh_original_root"),
        ("output_root", "output_root"),
        ("pixel_label_dir", "pixel_label_dir"),
        ("epochs", "epochs"),
        ("batch_size", "batch_size"),
        ("num_workers", "num_workers"),
        ("fixed_cam_threshold", "fixed_cam_threshold"),
        ("pixel_val_interval", "pixel_val_interval"),
        ("joint_cls_tolerance", "joint_cls_tolerance"),
        ("experiment_name", "experiment_name"),
        ("lora_dropout", "lora_dropout"),
        ("positive_separation_mode", "positive_separation_mode"),
        ("positive_token_weight", "positive_token_weight"),
        ("positive_top_ratio", "positive_top_ratio"),
        ("positive_bottom_ratio", "positive_bottom_ratio"),
        ("positive_pairwise_margin", "positive_pairwise_margin"),
        ("positive_foreground_margin", "positive_foreground_margin"),
        ("positive_background_margin", "positive_background_margin"),
        ("positive_separation_margin", "positive_separation_margin"),
        ("auxiliary_warmup_epochs", "auxiliary_warmup_epochs"),
        ("auxiliary_ramp_epochs", "auxiliary_ramp_epochs"),
        ("global_cam_weight", "global_cam_weight"),
        ("local_cam_weight", "local_cam_weight"),
        ("local_crop_size", "local_crop_size"),
        ("cam_early_stop_min_epoch", "cam_early_stop_min_epoch"),
        ("cam_early_stop_patience", "cam_early_stop_patience"),
        ("cam_early_stop_auprc_retention", "cam_early_stop_auprc_retention"),
        ("cam_early_stop_dice_retention", "cam_early_stop_dice_retention"),
        ("cam_early_stop_cls_tolerance", "cam_early_stop_cls_tolerance"),
    ]:
        value = getattr(args, arg_name, None)
        if value is not None:
            updates[cfg_name] = value

    boolean_value = getattr(args, "use_positive_token_separation", None)
    if boolean_value is not None:
        updates["use_positive_token_separation"] = bool(boolean_value)

    early_stop_value = getattr(args, "use_cam_early_stop", None)
    if early_stop_value is not None:
        updates["use_cam_early_stop"] = bool(early_stop_value)

    return replace(cfg, **updates)


def build_model_and_text(
    cfg: Config,
    class_names,
    class_to_idx,
    device: torch.device,
):
    try:
        import clip
        from lora.inject import inject_lora
        from lora.utils import (
            mark_only_lora_as_trainable,
            print_trainable_parameters,
        )
    except ImportError as exc:
        raise ImportError(
            "Training requires the project modules clip and lora."
        ) from exc

    clip_model, _ = clip.load(cfg.model_name, device=device)
    if device.type == "cuda":
        clip_model = clip_model.float()

    clip_model = inject_lora(
        model=clip_model,
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=list(cfg.lora_target_modules),
        target_layers=list(cfg.lora_target_layers),
        verbose=True,
    )
    mark_only_lora_as_trainable(clip_model)
    clip_model.logit_scale.requires_grad = bool(cfg.train_logit_scale)
    print_trainable_parameters(clip_model)

    prompt_dict = build_prompt_ensemble(
        class_names=class_names,
        background_class=cfg.background_class,
        positive_templates=cfg.positive_templates,
        negative_templates=cfg.negative_templates,
        negative_target=cfg.negative_target,
    )
    text_features = build_text_features(
        clip_model=clip_model,
        class_names=class_names,
        prompt_dict=prompt_dict,
        device=device,
    )

    model = CLIPTokenMILModel(
        clip_model=clip_model,
        text_features=text_features,
        background_index=class_to_idx[cfg.background_class],
        positive_index=class_to_idx[cfg.positive_class],
        cfg=cfg,
    ).to(device)
    return model, prompt_dict


def make_static_meta(cfg, class_names, class_to_idx, prompt_dict):
    return {
        "config": cfg.to_dict(),
        "class_names": list(class_names),
        "class_to_idx": dict(class_to_idx),
        "prompt_dict": {
            key: list(value)
            for key, value in prompt_dict.items()
        },
        "supervision_protocol": {
            "training": "image-level labels only",
            "pixel_masks": "validation checkpoint selection only",
            "threshold_search": False,
            "fixed_cam_threshold": cfg.fixed_cam_threshold,
        },
        "cam_protocol": {
            "fusion_mode": cfg.cam_fusion_mode,
            "evaluate_branch_cams": cfg.evaluate_branch_cams,
            "primary_cam": cfg.primary_cam_branch,
            "joint_metric_branch": cfg.joint_metric_branch,
            "global_cam": "global high-recall diagnostic",
            "local_cam": "primary localization branch",
            "fused_cam": "fusion diagnostic",
        },
    }


def _branch_summary(record: dict | None, branch: str):
    record = record or {}
    metrics = record.get("metrics", {})
    prefix = f"{branch}_cam_"
    return {
        f"best_{branch}_epoch": record.get("epoch"),
        f"best_{branch}_dice": metrics.get(prefix + "dice_pos"),
        f"best_{branch}_micro_dice": metrics.get(prefix + "micro_dice_pos"),
        f"best_{branch}_precision": metrics.get(prefix + "precision_pos"),
        f"best_{branch}_recall": metrics.get(prefix + "recall_pos"),
        f"best_{branch}_auprc": metrics.get(prefix + "auprc_pos"),
        f"best_{branch}_component_coverage_recall": metrics.get(
            prefix + "component_coverage_recall_pos"
        ),
        f"best_{branch}_pred_area_ratio": metrics.get(
            prefix + "positive_pred_area_ratio"
        ),
        f"best_{branch}_neg_fp_ratio": metrics.get(
            prefix + "neg_mean_fp_ratio"
        ),
        f"best_{branch}_response_pos_mean": metrics.get(
            f"{branch}_response_pos_mean"
        ),
        f"best_{branch}_response_pos_p90": metrics.get(
            f"{branch}_response_pos_p90"
        ),
        f"best_{branch}_response_neg_mean": metrics.get(
            f"{branch}_response_neg_mean"
        ),
    }


def compact_summary(manager: CheckpointManager, selection: dict):
    best_cls = manager.best_cls or {}
    best_cam = manager.best_cam or {}
    best_gate = manager.best_gate or manager.best_gate_fallback or {}
    best_joint = selection.get("best_joint") or {}

    best_cls_metrics = best_cls.get("metrics", {})
    best_cam_metrics = best_cam.get("metrics", {})
    best_gate_metrics = best_gate.get("metrics", {})
    best_joint_metrics = best_joint.get("metrics", {})
    joint_prefix = selection.get("joint_metric_prefix", "gated_cam_")

    summary = {
        "cam_fusion_mode": manager.cfg.cam_fusion_mode,
        "primary_cam_branch": manager.cfg.primary_cam_branch,
        "joint_metric_branch": manager.cfg.joint_metric_branch,
        "joint_cls_tolerance": manager.cfg.joint_cls_tolerance,
        "best_cls_epoch": best_cls.get("epoch"),
        "best_cls_macro_f1": best_cls_metrics.get("val_macro_f1"),
        "best_cls_balanced_acc": best_cls_metrics.get("val_balanced_acc"),
        "best_cls_f2": best_cls_metrics.get("val_f2_cls"),
        "best_gate_epoch": best_gate.get("epoch"),
        "best_gate_f2": best_gate_metrics.get("val_f2_cls"),
        "best_gate_specificity": best_gate_metrics.get(
            "val_specificity_cls"
        ),
        "best_cam_epoch": best_cam.get("epoch"),
        "best_cam_dice": best_cam_metrics.get("cam_dice_pos"),
        "best_cam_micro_dice": best_cam_metrics.get("cam_micro_dice_pos"),
        "best_cam_precision": best_cam_metrics.get("cam_precision_pos"),
        "best_cam_recall": best_cam_metrics.get("cam_recall_pos"),
        "best_cam_auprc": best_cam_metrics.get("cam_auprc_pos"),
        "best_cam_pred_area_ratio": best_cam_metrics.get(
            "cam_positive_pred_area_ratio"
        ),
        "best_cam_neg_fp_ratio": best_cam_metrics.get(
            "cam_neg_mean_fp_ratio"
        ),
        "best_joint_epoch": best_joint.get("epoch"),
        "best_joint_dice": best_joint_metrics.get(joint_prefix + "dice_pos"),
        "best_joint_micro_dice": best_joint_metrics.get(
            joint_prefix + "micro_dice_pos"
        ),
        "best_joint_precision": best_joint_metrics.get(
            joint_prefix + "precision_pos"
        ),
        "best_joint_recall": best_joint_metrics.get(
            joint_prefix + "recall_pos"
        ),
        "best_joint_auprc": best_joint_metrics.get(
            joint_prefix + "auprc_pos"
        ),
        "best_joint_component_coverage_recall": best_joint_metrics.get(
            joint_prefix + "component_coverage_recall_pos"
        ),
        "best_joint_pred_area_ratio": best_joint_metrics.get(
            joint_prefix + "positive_pred_area_ratio"
        ),
        "best_joint_neg_fp_ratio": best_joint_metrics.get(
            joint_prefix + "neg_mean_fp_ratio"
        ),
        "best_joint_neg_any_fp_rate": best_joint_metrics.get(
            joint_prefix + "neg_any_fp_rate"
        ),
        "joint_strict_constraints": selection.get("strict_constraints"),
        "effective_topk": best_joint_metrics.get("effective_topk"),
        "local_crop_count": best_joint_metrics.get("local_crop_count"),
    }

    for branch in ("global", "local", "fused"):
        summary.update(
            _branch_summary(manager.best_branches.get(branch), branch)
        )
    return summary


class CamCollapseMonitor:
    """Track Local-CAM retention and stop after persistent collapse.

    This monitor only consumes validation metrics. It does not modify the loss
    or send PLM pixels through the backward path.
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.best_local_auprc = 0.0
        self.best_local_dice = 0.0
        self.best_macro_f1 = 0.0
        self.bad_epochs = 0
        self.triggered = False
        self.stop_epoch = None
        self.reason = ""
        self.last_metrics = {}

    @staticmethod
    def _finite(value, default=0.0) -> float:
        try:
            value = float(value)
            return value if math.isfinite(value) else float(default)
        except Exception:
            return float(default)

    def update(self, epoch: int, metrics: dict) -> tuple[dict, bool]:
        metrics = dict(metrics)
        macro_f1 = self._finite(metrics.get("val_macro_f1"))
        self.best_macro_f1 = max(self.best_macro_f1, macro_f1)

        if metrics.get("pixel_evaluated", 0.0) < 0.5:
            metrics.update(
                {
                    "local_cam_auprc_retention": 1.0,
                    "local_cam_dice_retention": 1.0,
                    "cam_collapse_bad_epochs": float(self.bad_epochs),
                    "cam_early_stop_triggered": 0.0,
                }
            )
            return metrics, False

        local_auprc = self._finite(
            metrics.get("local_cam_auprc_pos", metrics.get("cam_auprc_pos"))
        )
        local_dice = self._finite(
            metrics.get("local_cam_dice_pos", metrics.get("cam_dice_pos"))
        )

        self.best_local_auprc = max(self.best_local_auprc, local_auprc)
        self.best_local_dice = max(self.best_local_dice, local_dice)

        auprc_retention = (
            local_auprc / self.best_local_auprc
            if self.best_local_auprc > 1e-12
            else 1.0
        )
        dice_retention = (
            local_dice / self.best_local_dice
            if self.best_local_dice > 1e-12
            else 1.0
        )
        classification_ok = (
            macro_f1
            >= self.best_macro_f1 - self.cfg.cam_early_stop_cls_tolerance
        )

        collapse = bool(
            epoch >= self.cfg.cam_early_stop_min_epoch
            and classification_ok
            and (
                auprc_retention
                < self.cfg.cam_early_stop_auprc_retention
                or dice_retention
                < self.cfg.cam_early_stop_dice_retention
            )
        )

        self.bad_epochs = self.bad_epochs + 1 if collapse else 0
        should_stop = bool(
            self.cfg.use_cam_early_stop
            and self.bad_epochs >= self.cfg.cam_early_stop_patience
        )

        metrics.update(
            {
                "best_local_cam_auprc_so_far": self.best_local_auprc,
                "best_local_cam_dice_so_far": self.best_local_dice,
                "local_cam_auprc_retention": auprc_retention,
                "local_cam_dice_retention": dice_retention,
                "cam_collapse_classification_ok": float(classification_ok),
                "cam_collapse_detected": float(collapse),
                "cam_collapse_bad_epochs": float(self.bad_epochs),
                "cam_early_stop_triggered": float(should_stop),
            }
        )
        self.last_metrics = {
            key: metrics[key]
            for key in (
                "best_local_cam_auprc_so_far",
                "best_local_cam_dice_so_far",
                "local_cam_auprc_retention",
                "local_cam_dice_retention",
                "cam_collapse_detected",
                "cam_collapse_bad_epochs",
            )
        }

        if should_stop:
            self.triggered = True
            self.stop_epoch = int(epoch)
            failed = []
            if auprc_retention < self.cfg.cam_early_stop_auprc_retention:
                failed.append(
                    "AUPRC "
                    f"{auprc_retention:.3f} < "
                    f"{self.cfg.cam_early_stop_auprc_retention:.3f}"
                )
            if dice_retention < self.cfg.cam_early_stop_dice_retention:
                failed.append(
                    "Dice "
                    f"{dice_retention:.3f} < "
                    f"{self.cfg.cam_early_stop_dice_retention:.3f}"
                )
            self.reason = "; ".join(failed) or "persistent CAM collapse"
        return metrics, should_stop

    def state_dict(self) -> dict:
        return self.to_dict()

    def load_state_dict(self, state: dict):
        self.best_local_auprc = self._finite(state.get("best_local_auprc"))
        self.best_local_dice = self._finite(state.get("best_local_dice"))
        self.best_macro_f1 = self._finite(state.get("best_macro_f1"))
        self.bad_epochs = int(state.get("bad_epochs", 0))
        self.triggered = bool(state.get("triggered", False))
        self.stop_epoch = state.get("stop_epoch")
        self.reason = str(state.get("reason", ""))
        self.last_metrics = dict(state.get("last_metrics", {}))

    def restore_from_history(self, history):
        self.best_local_auprc = 0.0
        self.best_local_dice = 0.0
        self.best_macro_f1 = 0.0
        self.bad_epochs = 0
        self.triggered = False
        self.stop_epoch = None
        self.reason = ""
        self.last_metrics = {}
        for item in history or []:
            self.update(int(item.get("epoch", 0)), item.get("metrics", {}))

    def to_dict(self) -> dict:
        return {
            "enabled": bool(self.cfg.use_cam_early_stop),
            "triggered": bool(self.triggered),
            "stop_epoch": self.stop_epoch,
            "reason": self.reason,
            "best_local_auprc": self.best_local_auprc,
            "best_local_dice": self.best_local_dice,
            "best_macro_f1": self.best_macro_f1,
            "bad_epochs": self.bad_epochs,
            "last_metrics": self.last_metrics,
            **self.last_metrics,
        }


def _copy_trainable_state(model, state: dict):
    current = {
        name: parameter
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }
    missing = sorted(set(current) - set(state))
    unexpected = sorted(set(state) - set(current))
    if missing or unexpected:
        raise RuntimeError(
            "Resume trainable-state mismatch. "
            f"missing={missing[:10]}, unexpected={unexpected[:10]}"
        )
    with torch.no_grad():
        for name, parameter in current.items():
            value = state[name].to(
                device=parameter.device,
                dtype=parameter.dtype,
            )
            parameter.copy_(value)


def _optimizer_to_device(optimizer, device: torch.device):
    for state in optimizer.state.values():
        for key, value in list(state.items()):
            if torch.is_tensor(value):
                state[key] = value.to(device)


def _load_resume_payload(
    resume_path: Path,
    model,
    optimizer,
    scheduler,
    scaler,
    manager: CheckpointManager,
    collapse_monitor,
    train_loader,
    device: torch.device,
) -> int:
    payload = torch.load(
        resume_path,
        map_location="cpu",
        weights_only=False,
    )
    if "trainable_state" not in payload:
        raise KeyError(f"Invalid resume checkpoint: {resume_path}")

    _copy_trainable_state(model, payload["trainable_state"])
    if payload.get("optimizer") is not None:
        optimizer.load_state_dict(payload["optimizer"])
        _optimizer_to_device(optimizer, device)
    if scheduler is not None and payload.get("scheduler") is not None:
        scheduler.load_state_dict(payload["scheduler"])
    if (
        scaler is not None
        and scaler.is_enabled()
        and payload.get("scaler") is not None
    ):
        scaler.load_state_dict(payload["scaler"])

    manager.restore_from_resume(payload)
    collapse_state = payload.get("collapse_state")
    if collapse_state:
        collapse_monitor.load_state_dict(collapse_state)
    else:
        collapse_monitor.restore_from_history(manager.history)

    exact_rng = restore_rng_state(payload.get("rng_state"), train_loader)
    resumed_epoch = int(payload.get("epoch", 0))
    print("=" * 100)
    print(f"[Resume] checkpoint: {resume_path}")
    print(f"[Resume] completed epoch: {resumed_epoch}")
    print(f"[Resume] next epoch: {resumed_epoch + 1}")
    if exact_rng:
        print("[Resume] RNG and sampler-generator states restored.")
    else:
        print(
            "[Resume Warning] Legacy V16 checkpoint has no RNG/sampler "
            "state. Model/optimizer/scheduler are restored, but the "
            "post-resume sample order may differ from an uninterrupted run."
        )
    print("=" * 100)
    return resumed_epoch + 1


def run_experiment(cfg: Config, resume_path: str | Path | None = None):
    seed_everything(cfg.seed, cfg.deterministic)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    output_dir = cfg.output_dir
    log_dir = output_dir / "logs"
    curve_dir = output_dir / "curves"
    tensorboard_dir = output_dir / "tensorboard"
    for path in (output_dir, log_dir, curve_dir, tensorboard_dir):
        path.mkdir(parents=True, exist_ok=True)

    write_json(cfg.to_dict(), output_dir / "config.json")

    class_names, class_to_idx = resolve_classes(
        cfg.data_root,
        cfg.background_class,
        cfg.positive_class,
    )
    train_dataset, val_dataset, train_loader, val_loader = (
        build_datasets_and_loaders(cfg, class_to_idx)
    )
    model, prompt_dict = build_model_and_text(
        cfg,
        class_names,
        class_to_idx,
        device,
    )

    positive_index = class_to_idx[cfg.positive_class]
    background_index = class_to_idx[cfg.background_class]

    loss_function = ImageLevelWSSSLoss(
        cfg,
        background_index=background_index,
        positive_index=positive_index,
    )
    validation_criterion = nn.CrossEntropyLoss(
        label_smoothing=cfg.label_smoothing
    )

    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg)
    amp_enabled, amp_dtype, scaler = get_amp_settings(cfg, device)

    static_meta = make_static_meta(
        cfg,
        class_names,
        class_to_idx,
        prompt_dict,
    )
    manager = CheckpointManager(cfg, static_meta)
    collapse_monitor = CamCollapseMonitor(cfg)
    csv_logger = FlexibleCSVLogger(log_dir / "train_log.csv")
    writer = build_summary_writer(tensorboard_dir)

    start_epoch = 1
    if resume_path is not None:
        resume_path = Path(resume_path)
        if not resume_path.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
        start_epoch = _load_resume_payload(
            resume_path=resume_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            manager=manager,
            collapse_monitor=collapse_monitor,
            train_loader=train_loader,
            device=device,
        )

    print("=" * 100)
    print("V16 STABLE GLOBAL-LOCAL CAM TRAINING")
    print(json.dumps(cfg.to_dict(), ensure_ascii=False, indent=2))
    print(
        f"device={device}, train={len(train_dataset)}, val={len(val_dataset)}"
    )
    print(
        "PLM masks are validation-only: no pixel loss, no backward, "
        "no threshold search."
    )
    print(
        f"fusion={cfg.cam_fusion_mode}, primary={cfg.primary_cam_branch}, "
        f"joint={cfg.joint_metric_branch}, threshold={cfg.fixed_cam_threshold}, "
        f"branch_eval={cfg.evaluate_branch_cams}"
    )
    print("=" * 100)

    for epoch in range(start_epoch, cfg.epochs + 1):
        train_metrics = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            loss_function=loss_function,
            device=device,
            cfg=cfg,
            epoch=epoch,
            amp_enabled=amp_enabled,
            amp_dtype=amp_dtype,
            scaler=scaler,
            positive_index=positive_index,
            background_index=background_index,
        )
        evaluate_pixels = bool(
            cfg.use_pixel_validation
            and epoch % max(1, cfg.pixel_val_interval) == 0
        )
        val_metrics = validate(
            model=model,
            loader=val_loader,
            criterion=validation_criterion,
            device=device,
            cfg=cfg,
            positive_index=positive_index,
            background_index=background_index,
            evaluate_pixels=evaluate_pixels,
            amp_enabled=amp_enabled,
            amp_dtype=amp_dtype,
        )

        metrics = {"epoch": epoch, **train_metrics, **val_metrics}
        metrics, should_stop = collapse_monitor.update(epoch, metrics)
        metrics = manager.update(
            model=model,
            epoch=epoch,
            metrics=metrics,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            collapse_state=collapse_monitor.state_dict(),
            train_loader=train_loader,
        )
        csv_logger.log(metrics)

        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                writer.add_scalar(key, value, epoch)

        print("=" * 100)
        print(
            f"Experiment={cfg.experiment_name}, Epoch={epoch}/{cfg.epochs}"
        )
        print(format_metrics(metrics))
        print("=" * 100)

        if should_stop:
            stop_payload = collapse_monitor.to_dict()
            write_json(stop_payload, output_dir / "cam_early_stop.json")
            print(
                "[CAM Early Stop] "
                f"epoch={epoch}, reason={stop_payload['reason']}. "
                "Use best_local_cam_lora.pt or best_joint_local_lora.pt; "
                "do not use latest_lora.pt for pseudo-label generation."
            )
            break

    selection = manager.finalize()
    plot_history(manager.history, curve_dir)
    writer.close()

    summary = compact_summary(manager, selection)
    early_stop_summary = collapse_monitor.to_dict()
    summary.update(
        {
            "early_stop_triggered": early_stop_summary["triggered"],
            "early_stop_epoch": early_stop_summary["stop_epoch"],
            "early_stop_reason": early_stop_summary["reason"],
            "last_local_auprc_retention": early_stop_summary.get(
                "local_cam_auprc_retention"
            ),
            "last_local_dice_retention": early_stop_summary.get(
                "local_cam_dice_retention"
            ),
        }
    )
    payload = {
        "experiment": cfg.experiment_name,
        "seed": cfg.seed,
        "summary": summary,
        "selection": selection,
        "early_stop": early_stop_summary,
    }
    write_json(payload, output_dir / "result_summary.json")

    print("=" * 100)
    print("Training finished")
    print(f"experiment={cfg.experiment_name}")
    print(format_metrics(summary))
    print(f"output={output_dir}")
    print("=" * 100)
    return payload


def run_many(
    experiments,
    experiment_names: Sequence[str],
    seeds: Sequence[int],
    args,
):
    failures = []
    total_runs = len(experiment_names) * len(seeds)
    run_index = 0

    for experiment_name in experiment_names:
        for seed in seeds:
            run_index += 1
            cfg = replace(experiments[experiment_name], seed=int(seed))
            cfg = apply_cli_overrides(cfg, args)

            print(
                f"[Group Progress] {run_index}/{total_runs} | "
                f"experiment={experiment_name} | seed={seed}"
            )

            if args.skip_existing and experiment_complete(cfg.output_dir):
                print(f"[Skip] completed: {cfg.output_dir}")
                continue

            try:
                resume_path = None
                if args.auto_resume:
                    candidate = cfg.output_dir / "checkpoints" / "resume_latest.pt"
                    if candidate.exists():
                        resume_path = candidate
                run_experiment(cfg, resume_path=resume_path)
            except Exception as exc:
                failures.append(
                    {
                        "experiment": experiment_name,
                        "seed": seed,
                        "error": repr(exc),
                    }
                )
                traceback.print_exc()
                if not args.continue_on_error:
                    raise
            finally:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    if failures:
        print("=" * 80)
        print("Failed runs")
        for item in failures:
            print(item)
        print("=" * 80)


def build_parser():
    parser = argparse.ArgumentParser(
        description="Stable Global-Local CLIP-LoRA CAM V16"
    )
    parser.add_argument("--exp", default="V16_B_pairwise_w0001")
    parser.add_argument("--group", default="v16_screen")
    parser.add_argument("--run-group", action="store_true")
    parser.add_argument("--list-experiments", action="store_true")
    parser.add_argument("--list-groups", action="store_true")
    parser.add_argument("--summarize-group", action="store_true")

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seeds", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)

    parser.add_argument("--data-root", type=str, default=None)
    parser.add_argument("--enh-root", type=str, default=None)
    parser.add_argument("--output-root", type=str, default=None)
    parser.add_argument("--pixel-label-dir", type=str, default=None)
    parser.add_argument("--fixed-cam-threshold", type=float, default=None)
    parser.add_argument("--pixel-val-interval", type=int, default=None)
    parser.add_argument("--joint-cls-tolerance", type=float, default=None)

    # Direct experiment overrides. These make the exact training configuration
    # explicit and prevent silent edits in the source file.
    parser.add_argument("--experiment-name", type=str, default=None)
    parser.add_argument("--lora-dropout", type=float, default=None)
    parser.add_argument(
        "--use-positive-token-separation",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument(
        "--positive-separation-mode",
        choices=["bounded_pairwise", "legacy_absolute"],
        default=None,
    )
    parser.add_argument("--positive-token-weight", type=float, default=None)
    parser.add_argument("--positive-top-ratio", type=float, default=None)
    parser.add_argument("--positive-bottom-ratio", type=float, default=None)
    parser.add_argument("--positive-pairwise-margin", type=float, default=None)
    parser.add_argument("--positive-foreground-margin", type=float, default=None)
    parser.add_argument("--positive-background-margin", type=float, default=None)
    parser.add_argument("--positive-separation-margin", type=float, default=None)
    parser.add_argument("--auxiliary-warmup-epochs", type=int, default=None)
    parser.add_argument("--auxiliary-ramp-epochs", type=int, default=None)
    parser.add_argument("--global-cam-weight", type=float, default=None)
    parser.add_argument("--local-cam-weight", type=float, default=None)
    parser.add_argument("--local-crop-size", type=int, default=None)

    parser.add_argument(
        "--use-cam-early-stop",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument("--cam-early-stop-min-epoch", type=int, default=None)
    parser.add_argument("--cam-early-stop-patience", type=int, default=None)
    parser.add_argument(
        "--cam-early-stop-auprc-retention",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--cam-early-stop-dice-retention",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--cam-early-stop-cls-tolerance",
        type=float,
        default=None,
    )

    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Resume a single run from checkpoints/resume_latest.pt.",
    )
    parser.add_argument(
        "--auto-resume",
        action="store_true",
        help="For each run, automatically use output/checkpoints/resume_latest.pt when present.",
    )
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    experiments = build_experiments()

    if args.resume is not None and (args.run_group or args.seeds is not None):
        raise ValueError(
            "--resume is only for one explicit run. Use --auto-resume "
            "with --run-group or --seeds."
        )

    if args.list_experiments:
        for name, cfg in experiments.items():
            print(
                f"{name}: input={cfg.model_input_size}, "
                f"topk={cfg.topk_mode}/{cfg.topk_ratio}, "
                f"local={cfg.use_local_mil}, "
                f"crop={cfg.local_crop_size}/{cfg.local_layout}, "
                f"primary={cfg.primary_cam_branch}, "
                f"pos_sep={cfg.use_positive_token_separation}/"
                f"{cfg.positive_separation_mode}/"
                f"w{cfg.positive_token_weight}/"
                f"top{cfg.positive_top_ratio}/"
                f"bottom{cfg.positive_bottom_ratio}/"
                f"margin{cfg.positive_pairwise_margin}, "
                f"schedule={cfg.auxiliary_warmup_epochs}+"
                f"{cfg.auxiliary_ramp_epochs}, "
                f"early_stop={cfg.use_cam_early_stop}"
            )
        return

    if args.list_groups:
        for group_name, names in EXPERIMENT_GROUPS.items():
            print(f"{group_name}: {', '.join(names)}")
        print(f"all: {', '.join(experiments.keys())}")
        return

    seeds = parse_seed_list(args.seeds, args.seed)
    names = get_group(args.group, experiments)

    output_root = (
        args.output_root
        if args.output_root is not None
        else Config().output_root
    )
    if args.summarize_group:
        summary_dir = Path(output_root) / "group_summaries"
        seed_label = "-".join(str(seed) for seed in seeds)
        summarize_runs(
            experiment_names=names,
            seeds=seeds,
            output_root=output_root,
            output_csv=(
                summary_dir
                / f"{args.group}_seeds_{seed_label}_per_run.csv"
            ),
        )
        return

    if args.run_group:
        run_many(experiments, names, seeds, args)
        summary_dir = Path(output_root) / "group_summaries"
        seed_label = "-".join(str(seed) for seed in seeds)
        summarize_runs(
            experiment_names=names,
            seeds=seeds,
            output_root=output_root,
            output_csv=(
                summary_dir
                / f"{args.group}_seeds_{seed_label}_per_run.csv"
            ),
        )
        return

    if args.exp not in experiments:
        raise KeyError(
            f"Unknown experiment '{args.exp}'. Use --list-experiments."
        )

    # V16 fix: --seeds also works in single-experiment mode. V13 silently
    # ignored --seeds unless --run-group was supplied.
    if args.seeds is not None:
        run_many(experiments, [args.exp], seeds, args)
        summary_dir = Path(output_root) / "group_summaries"
        seed_label = "-".join(str(seed) for seed in seeds)
        summarize_runs(
            experiment_names=[args.exp],
            seeds=seeds,
            output_root=output_root,
            output_csv=(
                summary_dir
                / f"{args.exp}_seeds_{seed_label}_per_run.csv"
            ),
        )
        return

    cfg = replace(experiments[args.exp], seed=args.seed)
    cfg = apply_cli_overrides(cfg, args)
    resume_path = args.resume
    if resume_path is None and args.auto_resume:
        candidate = cfg.output_dir / "checkpoints" / "resume_latest.pt"
        if candidate.exists():
            resume_path = candidate
    run_experiment(cfg, resume_path=resume_path)


if __name__ == "__main__":
    main()

