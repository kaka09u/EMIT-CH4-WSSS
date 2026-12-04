# -*- coding: utf-8 -*-
from __future__ import annotations

import csv
import json
import math
import os
import random
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import numpy as np
import torch


class FlexibleCSVLogger:
    """
    Rewrites the CSV with the union of all observed keys. This keeps non-pixel
    epochs represented by blank fields instead of misleading zeros.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.rows: List[dict] = []
        if self.path.exists():
            try:
                with open(self.path, "r", encoding="utf-8-sig") as handle:
                    self.rows = list(csv.DictReader(handle))
            except Exception:
                self.rows = []

    def log(self, row: dict):
        self.rows.append(dict(row))
        fieldnames: List[str] = []
        seen = set()
        for current in self.rows:
            for key in current:
                if key not in seen:
                    seen.add(key)
                    fieldnames.append(key)

        with open(self.path, "w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for current in self.rows:
                writer.writerow(current)


class NullSummaryWriter:
    def add_scalar(self, *args, **kwargs):
        return None

    def close(self):
        return None


def build_summary_writer(path: str | Path):
    try:
        from torch.utils.tensorboard import SummaryWriter
        return SummaryWriter(str(path))
    except Exception as exc:
        print(f"[Warning] TensorBoard unavailable; using no-op writer: {exc}")
        return NullSummaryWriter()


def write_json(payload: dict, path: str | Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def format_metrics(metrics: dict) -> str:
    lines = []
    for key, value in metrics.items():
        if isinstance(value, (float, int, np.floating, np.integer)):
            if isinstance(value, float) and not math.isfinite(value):
                lines.append(f"{key}: {value}")
            else:
                lines.append(f"{key}: {float(value):.6f}")
        else:
            lines.append(f"{key}: {value}")
    return "\n".join(lines)


def plot_history(history: Sequence[dict], output_dir: str | Path):
    if not history:
        return
    os.environ.setdefault("MPLBACKEND", "Agg")
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"[Warning] matplotlib unavailable: {exc}")
        return

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    epochs = [int(item["epoch"]) for item in history]

    groups = {
        "losses": [
            "train_total",
            "train_classification",
            "val_loss",
        ],
        "classification": [
            "val_acc",
            "val_balanced_acc",
            "val_macro_f1",
            "val_f2_cls",
        ],
        "cam_overlap": [
            "cam_dice_pos",
            "cam_micro_dice_pos",
            "gated_cam_dice_pos",
            "gated_cam_micro_dice_pos",
        ],
        "cam_precision_recall": [
            "cam_precision_pos",
            "cam_recall_pos",
            "gated_cam_precision_pos",
            "gated_cam_recall_pos",
        ],
        "cam_auprc": [
            "cam_auprc_pos",
            "gated_cam_auprc_pos",
            "global_cam_auprc_pos",
            "local_cam_auprc_pos",
            "fused_cam_auprc_pos",
        ],
        "cam_area_fp": [
            "cam_positive_pred_area_ratio",
            "gated_cam_positive_pred_area_ratio",
            "cam_neg_mean_fp_ratio",
            "gated_cam_neg_mean_fp_ratio",
        ],
        "branch_cam_dice": [
            "global_cam_dice_pos",
            "local_cam_dice_pos",
            "fused_cam_dice_pos",
        ],
        "branch_cam_precision": [
            "global_cam_precision_pos",
            "local_cam_precision_pos",
            "fused_cam_precision_pos",
        ],
        "branch_cam_recall": [
            "global_cam_recall_pos",
            "local_cam_recall_pos",
            "fused_cam_recall_pos",
        ],
        "branch_cam_area": [
            "global_cam_positive_pred_area_ratio",
            "local_cam_positive_pred_area_ratio",
            "fused_cam_positive_pred_area_ratio",
        ],
        "branch_response": [
            "global_response_pos_mean",
            "local_response_pos_mean",
            "fused_response_pos_mean",
            "global_response_neg_mean",
            "local_response_neg_mean",
            "fused_response_neg_mean",
        ],
        "token_diagnostics": [
            "val_positive_token_gap",
            "val_negative_top_logit",
        ],
    }

    for filename, keys in groups.items():
        plt.figure(figsize=(9, 6))
        plotted = False
        for key in keys:
            values = []
            for item in history:
                value = item["metrics"].get(key, float("nan"))
                try:
                    values.append(float(value))
                except Exception:
                    values.append(float("nan"))
            if np.isfinite(np.asarray(values, dtype=np.float64)).any():
                plt.plot(epochs, values, marker="o", label=key)
                plotted = True
        if plotted:
            plt.xlabel("Epoch")
            plt.ylabel(filename)
            plt.grid(True, alpha=0.3)
            plt.legend()
            plt.tight_layout()
            plt.savefig(output_dir / f"{filename}.png", dpi=160)
        plt.close()


def read_json(path: str | Path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def experiment_complete(output_dir: str | Path) -> bool:
    output_dir = Path(output_dir)
    return (
        (output_dir / "checkpoints" / "best_joint_lora.pt").exists()
        and (output_dir / "result_summary.json").exists()
    )


def summarize_runs(
    experiment_names: Sequence[str],
    seeds: Sequence[int],
    output_root: str | Path,
    output_csv: str | Path,
):
    rows = []
    output_root = Path(output_root)
    for experiment in experiment_names:
        for seed in seeds:
            summary_path = (
                output_root
                / experiment
                / f"seed_{seed}"
                / "result_summary.json"
            )
            if not summary_path.exists():
                continue
            payload = read_json(summary_path)
            row = {
                "experiment": experiment,
                "seed": seed,
            }
            row.update(payload.get("summary", {}))
            rows.append(row)

    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        print("No completed summaries found.")
        return []

    fields = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fields.append(key)

    with open(output_csv, "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    # Mean/std summary for numeric columns.
    grouped = {}
    for row in rows:
        grouped.setdefault(row["experiment"], []).append(row)

    mean_std_rows = []
    for experiment, exp_rows in grouped.items():
        summary = {"experiment": experiment, "num_runs": len(exp_rows)}
        for key in fields:
            if key in {"experiment", "seed"}:
                continue
            values = []
            for row in exp_rows:
                try:
                    value = float(row.get(key, float("nan")))
                except Exception:
                    continue
                if math.isfinite(value):
                    values.append(value)
            if values:
                summary[f"{key}_mean"] = float(np.mean(values))
                summary[f"{key}_std"] = float(np.std(values, ddof=0))
        mean_std_rows.append(summary)

    mean_std_path = output_csv.with_name(
        output_csv.stem + "_mean_std.csv"
    )
    mean_fields = []
    seen = set()
    for row in mean_std_rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                mean_fields.append(key)
    with open(mean_std_path, "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=mean_fields)
        writer.writeheader()
        writer.writerows(mean_std_rows)

    print(f"Per-run summary: {output_csv}")
    print(f"Mean/std summary: {mean_std_path}")
    return rows

