# -*- coding: utf-8 -*-
from __future__ import annotations

import json
import math
import random
import shutil
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch


def save_lora_weights(model, path):
    try:
        from lora.utils import save_lora_weights as project_save_lora_weights
    except ImportError as exc:
        raise ImportError(
            "Project module lora.utils is required for checkpoint saving."
        ) from exc
    return project_save_lora_weights(model, path)


def _finite(value, default=-float("inf")):
    try:
        value = float(value)
        return value if math.isfinite(value) else default
    except Exception:
        return default


def classification_score(metrics: Dict[str, float]) -> float:
    return (
        0.45 * _finite(metrics.get("val_macro_f1"), 0.0)
        + 0.25 * _finite(metrics.get("val_balanced_acc"), 0.0)
        + 0.15 * _finite(metrics.get("val_auroc"), 0.0)
        + 0.10 * _finite(metrics.get("val_auprc"), 0.0)
        + 0.05 * _finite(metrics.get("val_f2_cls"), 0.0)
    )


def save_json(payload: dict, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def copy_checkpoint(source: Path, destination: Path):
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def extract_trainable_state(model) -> Dict[str, torch.Tensor]:
    return {
        name: parameter.detach().cpu()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }


def capture_rng_state(train_loader=None) -> dict:
    """Capture RNG/generator state at an epoch boundary.

    Older V16 checkpoints do not contain this field. They can still be
    resumed, but the sample order after the restart may differ from the
    uninterrupted trajectory.
    """
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "sampler_generator": None,
        "loader_generator": None,
    }
    if train_loader is not None:
        sampler = getattr(train_loader, "sampler", None)
        sampler_generator = getattr(sampler, "generator", None)
        loader_generator = getattr(train_loader, "generator", None)
        if sampler_generator is not None:
            state["sampler_generator"] = sampler_generator.get_state()
        if loader_generator is not None:
            state["loader_generator"] = loader_generator.get_state()
    return state


def restore_rng_state(state: dict | None, train_loader=None) -> bool:
    """Restore RNG/generator state. Returns False for legacy checkpoints."""
    if not state:
        return False
    if state.get("python") is not None:
        random.setstate(state["python"])
    if state.get("numpy") is not None:
        np.random.set_state(state["numpy"])
    if state.get("torch") is not None:
        torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and state.get("cuda") is not None:
        torch.cuda.set_rng_state_all(state["cuda"])
    if train_loader is not None:
        sampler = getattr(train_loader, "sampler", None)
        sampler_generator = getattr(sampler, "generator", None)
        loader_generator = getattr(train_loader, "generator", None)
        if sampler_generator is not None and state.get("sampler_generator") is not None:
            sampler_generator.set_state(state["sampler_generator"])
        if loader_generator is not None and state.get("loader_generator") is not None:
            loader_generator.set_state(state["loader_generator"])
    return True


class CheckpointManager:
    def __init__(self, cfg, static_meta: dict):
        self.cfg = cfg
        self.output_dir = cfg.output_dir
        self.checkpoint_dir = self.output_dir / "checkpoints"
        self.candidate_dir = self.checkpoint_dir / "pixel_candidates"
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.candidate_dir.mkdir(parents=True, exist_ok=True)

        self.static_meta = static_meta
        self.history: List[dict] = []
        self.candidates: List[dict] = []

        self.best_acc = -float("inf")
        self.best_cls = None
        self.best_gate = None
        self.best_gate_fallback = None
        self.best_cam = None
        self.best_branches = {
            "global": None,
            "local": None,
            "fused": None,
        }

    def state_dict(self) -> dict:
        return {
            "history": self.history,
            "candidates": self.candidates,
            "best_acc": self.best_acc,
            "best_cls": self.best_cls,
            "best_gate": self.best_gate,
            "best_gate_fallback": self.best_gate_fallback,
            "best_cam": self.best_cam,
            "best_branches": self.best_branches,
        }

    def _reset_tracking(self):
        self.history = []
        self.candidates = []
        self.best_acc = -float("inf")
        self.best_cls = None
        self.best_gate = None
        self.best_gate_fallback = None
        self.best_cam = None
        self.best_branches = {"global": None, "local": None, "fused": None}

    def _rebuild_from_history(self, history: List[dict]):
        """Reconstruct selection state for legacy V16 resume files."""
        self._reset_tracking()
        self.history = list(history or [])
        for item in self.history:
            epoch = int(item.get("epoch", 0))
            metrics = dict(item.get("metrics", {}))
            val_acc = _finite(metrics.get("val_acc"))
            if val_acc > self.best_acc:
                self.best_acc = val_acc
            if self._better_cls(metrics):
                self.best_cls = {"epoch": epoch, "metrics": metrics}

            gate_score = _finite(metrics.get("val_f2_cls"))
            if (
                self.best_gate_fallback is None
                or gate_score > _finite(
                    self.best_gate_fallback["metrics"].get("val_f2_cls")
                )
            ):
                self.best_gate_fallback = {"epoch": epoch, "metrics": metrics}
            if _finite(metrics.get("val_specificity_cls")) >= self.cfg.gate_min_specificity:
                if (
                    self.best_gate is None
                    or gate_score > _finite(self.best_gate["metrics"].get("val_f2_cls"))
                ):
                    self.best_gate = {"epoch": epoch, "metrics": metrics}

            if metrics.get("pixel_evaluated", 0.0) < 0.5:
                continue
            lora_path = self.candidate_dir / f"epoch_{epoch:03d}_lora.pt"
            if not lora_path.exists():
                continue
            candidate = {
                "epoch": epoch,
                "metrics": metrics,
                "lora_path": str(lora_path),
            }
            self.candidates.append(candidate)
            if self._better_cam(metrics):
                self.best_cam = candidate
            for branch in ("global", "local", "fused"):
                if f"{branch}_cam_dice_pos" not in metrics:
                    continue
                if self._better_branch(branch, metrics):
                    self.best_branches[branch] = candidate

    def restore_from_resume(self, payload: dict):
        manager_state = payload.get("manager_state")
        if manager_state:
            self.history = list(manager_state.get("history", []))
            self.candidates = list(manager_state.get("candidates", []))
            self.best_acc = float(manager_state.get("best_acc", -float("inf")))
            self.best_cls = manager_state.get("best_cls")
            self.best_gate = manager_state.get("best_gate")
            self.best_gate_fallback = manager_state.get("best_gate_fallback")
            self.best_cam = manager_state.get("best_cam")
            self.best_branches = manager_state.get(
                "best_branches",
                {"global": None, "local": None, "fused": None},
            )
        else:
            self._rebuild_from_history(payload.get("history", []))

    def _save_lora(self, model, filename: str, meta: dict):
        path = self.checkpoint_dir / filename
        save_lora_weights(model, path)
        save_json(
            {**self.static_meta, **meta},
            path.with_suffix(".json"),
        )
        return path

    def _save_candidate(self, model, epoch: int, metrics: dict):
        lora_path = self.candidate_dir / f"epoch_{epoch:03d}_lora.pt"
        save_lora_weights(model, lora_path)
        meta_path = self.candidate_dir / f"epoch_{epoch:03d}_metrics.json"
        save_json(
            {
                "epoch": epoch,
                "metrics": metrics,
                "lora_path": str(lora_path),
            },
            meta_path,
        )
        record = {
            "epoch": epoch,
            "metrics": dict(metrics),
            "lora_path": str(lora_path),
        }
        self.candidates.append(record)
        return record

    def _better_cls(self, metrics: dict) -> bool:
        if self.best_cls is None:
            return True
        current_f1 = _finite(metrics.get("val_macro_f1"))
        best_f1 = _finite(self.best_cls["metrics"].get("val_macro_f1"))
        tolerance = float(self.cfg.cls_f1_tolerance)

        if current_f1 > best_f1 + tolerance:
            return True
        if abs(current_f1 - best_f1) <= tolerance:
            current_loss = _finite(metrics.get("val_loss"), float("inf"))
            best_loss = _finite(
                self.best_cls["metrics"].get("val_loss"),
                float("inf"),
            )
            if current_loss < best_loss - 1e-12:
                return True
            if abs(current_loss - best_loss) <= 1e-12:
                return _finite(metrics.get("val_auroc")) > _finite(
                    self.best_cls["metrics"].get("val_auroc")
                )
        return False

    @staticmethod
    def _lexicographic_better(
        metrics: dict,
        best_metrics: dict,
        keys,
    ) -> bool:
        for key, larger_is_better in keys:
            current = _finite(
                metrics.get(key),
                default=-float("inf") if larger_is_better else float("inf"),
            )
            best = _finite(
                best_metrics.get(key),
                default=-float("inf") if larger_is_better else float("inf"),
            )
            if abs(current - best) <= 1e-12:
                continue
            return current > best if larger_is_better else current < best
        return False

    def _better_cam(self, metrics: dict) -> bool:
        if self.best_cam is None:
            return True
        # V16 selects the primary/local CAM by threshold-independent AUPRC
        # first, then uses the fixed-threshold metrics as tie-breakers.
        keys = (
            ("cam_auprc_pos", True),
            ("cam_dice_pos", True),
            ("cam_precision_pos", True),
            ("cam_micro_dice_pos", True),
            ("cam_component_coverage_recall_pos", True),
            ("cam_neg_mean_fp_ratio", False),
        )
        return self._lexicographic_better(
            metrics,
            self.best_cam["metrics"],
            keys,
        )

    def _better_branch(self, branch: str, metrics: dict) -> bool:
        current_best = self.best_branches.get(branch)
        if current_best is None:
            return True

        if branch == "local":
            # V16: local CAM is the primary localization branch. Select a
            # balanced map rather than a tiny high-precision map.
            keys = (
                ("local_cam_auprc_pos", True),
                ("local_cam_dice_pos", True),
                ("local_cam_precision_pos", True),
                ("local_cam_micro_dice_pos", True),
                ("local_cam_component_coverage_recall_pos", True),
                ("local_cam_neg_mean_fp_ratio", False),
                ("local_cam_positive_pred_area_ratio", False),
            )
        else:
            keys = (
                (f"{branch}_cam_dice_pos", True),
                (f"{branch}_cam_auprc_pos", True),
                (f"{branch}_cam_precision_pos", True),
                (f"{branch}_cam_micro_dice_pos", True),
                (f"{branch}_cam_component_coverage_recall_pos", True),
                (f"{branch}_cam_neg_mean_fp_ratio", False),
            )

        return self._lexicographic_better(
            metrics,
            current_best["metrics"],
            keys,
        )

    def _save_branch_best(self, branch: str, candidate: dict):
        self.best_branches[branch] = candidate
        target_name = f"best_{branch}_cam_lora.pt"
        source = Path(candidate["lora_path"])
        copy_checkpoint(source, self.checkpoint_dir / target_name)
        payload = {
            **self.static_meta,
            "branch": branch,
            "epoch": candidate["epoch"],
            "metrics": candidate["metrics"],
        }
        save_json(
            payload,
            self.checkpoint_dir / target_name.replace(".pt", ".json"),
        )
        # Backward-compatible alias used by V12 scripts.
        if branch == "local":
            copy_checkpoint(
                source,
                self.checkpoint_dir / "best_local_core_lora.pt",
            )
            save_json(
                payload,
                self.checkpoint_dir / "best_local_core_lora.json",
            )
            # V16 ranking is AUPRC-first, so expose an explicit alias for
            # downstream CAM-generation scripts and experiment records.
            copy_checkpoint(
                source,
                self.checkpoint_dir / "best_local_auprc_lora.pt",
            )
            save_json(
                payload,
                self.checkpoint_dir / "best_local_auprc_lora.json",
            )

    def update(
        self,
        model,
        epoch: int,
        metrics: dict,
        optimizer=None,
        scheduler=None,
        scaler=None,
        collapse_state=None,
        train_loader=None,
    ):
        metrics = dict(metrics)
        metrics["classification_score"] = classification_score(metrics)
        self.history.append({"epoch": epoch, "metrics": metrics})

        val_acc = _finite(metrics.get("val_acc"))
        if val_acc > self.best_acc:
            self.best_acc = val_acc
            self._save_lora(
                model,
                "best_acc_lora.pt",
                {"epoch": epoch, "metrics": metrics},
            )

        if self._better_cls(metrics):
            self.best_cls = {"epoch": epoch, "metrics": metrics}
            self._save_lora(
                model,
                "best_cls_lora.pt",
                {"epoch": epoch, "metrics": metrics},
            )

        gate_score = _finite(metrics.get("val_f2_cls"))
        if (
            self.best_gate_fallback is None
            or gate_score
            > _finite(self.best_gate_fallback["metrics"].get("val_f2_cls"))
        ):
            self.best_gate_fallback = {"epoch": epoch, "metrics": metrics}
            self._save_lora(
                model,
                "best_gate_fallback_lora.pt",
                {"epoch": epoch, "metrics": metrics},
            )

        specificity = _finite(metrics.get("val_specificity_cls"))
        if specificity >= self.cfg.gate_min_specificity:
            if (
                self.best_gate is None
                or gate_score
                > _finite(self.best_gate["metrics"].get("val_f2_cls"))
            ):
                self.best_gate = {"epoch": epoch, "metrics": metrics}
                self._save_lora(
                    model,
                    "best_gate_lora.pt",
                    {"epoch": epoch, "metrics": metrics},
                )

        if metrics.get("pixel_evaluated", 0.0) >= 0.5:
            candidate = self._save_candidate(model, epoch, metrics)

            if self._better_cam(metrics):
                self.best_cam = candidate
                copy_checkpoint(
                    Path(candidate["lora_path"]),
                    self.checkpoint_dir / "best_cam_lora.pt",
                )
                save_json(
                    {
                        **self.static_meta,
                        "epoch": epoch,
                        "metrics": metrics,
                    },
                    self.checkpoint_dir / "best_cam_lora.json",
                )

            if self.cfg.save_branch_checkpoints:
                for branch in ("global", "local", "fused"):
                    if f"{branch}_cam_dice_pos" not in metrics:
                        continue
                    if self._better_branch(branch, metrics):
                        self._save_branch_best(branch, candidate)

        self._save_lora(
            model,
            "latest_lora.pt",
            {"epoch": epoch, "metrics": metrics},
        )

        if (
            optimizer is not None
            and epoch % max(1, self.cfg.save_resume_every) == 0
        ):
            resume_payload = {
                "epoch": epoch,
                "trainable_state": extract_trainable_state(model),
                "optimizer": optimizer.state_dict(),
                "scheduler": (
                    scheduler.state_dict() if scheduler is not None else None
                ),
                "scaler": (
                    scaler.state_dict()
                    if scaler is not None and scaler.is_enabled()
                    else None
                ),
                "history": self.history,
                "manager_state": self.state_dict(),
                "collapse_state": collapse_state,
                "rng_state": capture_rng_state(train_loader),
            }
            torch.save(
                resume_payload,
                self.checkpoint_dir / "resume_latest.pt",
            )

        return metrics

    def _joint_prefix(self) -> str:
        branch = str(getattr(self.cfg, "joint_metric_branch", "primary")).lower()
        if branch == "primary":
            return "gated_cam_"
        if branch not in {"global", "local", "fused"}:
            raise ValueError(
                "joint_metric_branch must be primary/global/local/fused, got "
                f"{self.cfg.joint_metric_branch!r}."
            )
        return f"{branch}_gated_cam_"

    def finalize(self):
        if not self.candidates:
            result = {
                "best_joint": None,
                "best_branches": self.best_branches,
                "reason": "No pixel-evaluated candidate was saved.",
            }
            save_json(result, self.checkpoint_dir / "pixel_selection.json")
            return result

        best_bacc = max(
            _finite(item["metrics"].get("val_balanced_acc"))
            for item in self.history
        )
        classification_floor = best_bacc - self.cfg.joint_cls_tolerance
        prefix = self._joint_prefix()

        strict = []
        relaxed = []
        for candidate in self.candidates:
            metrics = candidate["metrics"]
            if _finite(metrics.get("val_balanced_acc")) < classification_floor:
                continue
            relaxed.append(candidate)

            mean_fp_ok = (
                _finite(
                    metrics.get(prefix + "neg_mean_fp_ratio"),
                    float("inf"),
                )
                <= self.cfg.joint_max_negative_fp_ratio
            )
            any_fp_ok = (
                _finite(
                    metrics.get(prefix + "neg_any_fp_rate"),
                    float("inf"),
                )
                <= self.cfg.joint_max_negative_any_fp_rate
            )
            if mean_fp_ok and any_fp_ok:
                strict.append(candidate)

        pool = strict if strict else relaxed
        strict_constraints = bool(strict)
        if not pool:
            pool = list(self.candidates)
            strict_constraints = False

        def rank(candidate):
            metrics = candidate["metrics"]
            return (
                _finite(metrics.get(prefix + "auprc_pos")),
                _finite(metrics.get(prefix + "dice_pos")),
                _finite(metrics.get(prefix + "precision_pos")),
                _finite(metrics.get(prefix + "micro_dice_pos")),
                _finite(metrics.get(prefix + "component_coverage_recall_pos")),
                -_finite(
                    metrics.get(prefix + "neg_mean_fp_ratio"),
                    float("inf"),
                ),
                -_finite(
                    metrics.get(prefix + "positive_pred_area_ratio"),
                    float("inf"),
                ),
                _finite(metrics.get("val_balanced_acc")),
            )

        best_joint = max(pool, key=rank)
        source = Path(best_joint["lora_path"])
        copy_checkpoint(source, self.checkpoint_dir / "best_joint_lora.pt")
        joint_branch = str(getattr(self.cfg, "joint_metric_branch", "primary"))
        if joint_branch in {"local", "fused", "global"}:
            copy_checkpoint(
                source,
                self.checkpoint_dir / f"best_{joint_branch}_joint_lora.pt",
            )

        result = {
            "best_bacc": best_bacc,
            "classification_floor": classification_floor,
            "joint_cls_tolerance": self.cfg.joint_cls_tolerance,
            "joint_metric_branch": joint_branch,
            "joint_metric_prefix": prefix,
            "strict_constraints": strict_constraints,
            "best_cam": self.best_cam,
            "best_joint": best_joint,
            "best_branches": self.best_branches,
            "joint_max_negative_fp_ratio": (
                self.cfg.joint_max_negative_fp_ratio
            ),
            "joint_max_negative_any_fp_rate": (
                self.cfg.joint_max_negative_any_fp_rate
            ),
            "fixed_cam_threshold": self.cfg.fixed_cam_threshold,
        }
        save_json(
            {**self.static_meta, **result},
            self.checkpoint_dir / "pixel_selection.json",
        )
        joint_meta = {
            **self.static_meta,
            "epoch": best_joint["epoch"],
            "metrics": best_joint["metrics"],
            "joint_metric_branch": joint_branch,
            "joint_metric_prefix": prefix,
            "strict_constraints": strict_constraints,
        }
        save_json(
            joint_meta,
            self.checkpoint_dir / "best_joint_lora.json",
        )
        if joint_branch in {"local", "fused", "global"}:
            save_json(
                joint_meta,
                self.checkpoint_dir / f"best_{joint_branch}_joint_lora.json",
            )
        return result

