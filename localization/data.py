# -*- coding: utf-8 -*-
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision.transforms import Compose, Normalize, Resize, ToTensor

try:
    import rasterio
    HAS_RASTERIO = True
except Exception:
    HAS_RASTERIO = False

try:
    from torchvision.transforms import InterpolationMode
    BICUBIC = InterpolationMode.BICUBIC
except Exception:
    BICUBIC = Image.BICUBIC

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def convert_image_to_rgb(image: Image.Image) -> Image.Image:
    return image.convert("RGB")


def build_source_transform(source_size: int = 128) -> Compose:
    """
    Dataset-level transform.

    The source crop keeps its original 128x128 spatial coverage. The model later
    resizes this tensor to 128 or 224 without expanding the geographic window.
    """
    return Compose(
        [
            Resize((source_size, source_size), interpolation=BICUBIC),
            convert_image_to_rgb,
            ToTensor(),
            Normalize(CLIP_MEAN, CLIP_STD),
        ]
    )


def methane_collate_fn(batch):
    """
    Robust collate that drops accidental PIL-only auxiliary fields while
    preserving tensors, labels, image ids and metadata.
    """
    from PIL import Image as PILImage
    from torch.utils.data._utils.collate import default_collate

    cleaned = []
    for sample in batch:
        if not isinstance(sample, dict):
            raise TypeError(
                "MethaneVOCDataset must return a dict. "
                f"Got: {type(sample).__name__}"
            )
        current = {
            key: value
            for key, value in sample.items()
            if not isinstance(value, PILImage.Image)
        }
        cleaned.append(current)
    return default_collate(cleaned)


def seed_worker(worker_id: int):
    """Deterministically seed NumPy/Python inside each DataLoader worker."""
    import random

    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def resolve_classes(data_root: str, background_class: str, positive_class: str):
    try:
        from datasets.methane_voc import collect_classes_from_xml
    except ImportError as exc:
        raise ImportError(
            "Project module datasets.methane_voc is required for training."
        ) from exc
    xml_classes = collect_classes_from_xml(Path(data_root) / "Annotations")
    if not xml_classes:
        raise RuntimeError(
            f"No object classes found under {Path(data_root) / 'Annotations'}"
        )

    background_class = background_class.lower()
    normalized = [str(name).strip().lower() for name in xml_classes]
    class_names = [background_class] + [
        name for name in normalized if name != background_class
    ]
    if positive_class.lower() not in class_names:
        raise KeyError(
            f"Positive class '{positive_class}' not found. "
            f"Resolved classes: {class_names}"
        )
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}
    return class_names, class_to_idx


def find_enh_file(enh_root: str | Path, image_id: str) -> Path | None:
    root = Path(enh_root)
    stem = Path(str(image_id)).stem
    exts = (
        ".tif", ".tiff", ".TIF", ".TIFF",
        ".png", ".jpg", ".jpeg", ".PNG", ".JPG", ".JPEG",
    )

    for ext in exts:
        candidate = root / f"{stem}{ext}"
        if candidate.exists():
            return candidate

    candidates: List[Path] = []
    for ext in exts:
        candidates.extend(root.glob(f"*{stem}*{ext}"))
    if not candidates:
        return None
    return sorted(candidates, key=lambda item: (len(item.name), item.name))[0]


def read_enh_stat(path: Path | None) -> Dict[str, float] | None:
    if path is None:
        return None
    try:
        suffix = path.suffix.lower()
        if suffix in {".tif", ".tiff"} and HAS_RASTERIO:
            with rasterio.open(path) as src:
                arr = src.read(1).astype(np.float32)
                nodata = src.nodata
            valid = np.isfinite(arr)
            if nodata is not None:
                valid &= arr != nodata
            values = arr[valid]
        else:
            arr = np.asarray(Image.open(path).convert("L"), dtype=np.float32)
            values = arr[np.isfinite(arr)]

        if values.size == 0:
            return None

        p1, p99 = np.percentile(values, [1, 99])
        values = values[(values >= p1) & (values <= p99)]
        if values.size == 0:
            return None

        return {
            "mean": float(np.mean(values)),
            "p90": float(np.percentile(values, 90)),
            "p95": float(np.percentile(values, 95)),
            "p99": float(np.percentile(values, 99)),
            "max": float(np.max(values)),
        }
    except Exception as exc:
        print(f"[Warning] Failed to read ENH statistic: {path}, error={exc}")
        return None


def _load_or_build_enh_stats(
    dataset,
    enh_root: str,
    cache_path: Path | None,
) -> Dict[str, Dict[str, float] | None]:
    if cache_path is not None and cache_path.exists():
        try:
            with open(cache_path, "r", encoding="utf-8") as handle:
                payload = json.load(handle)
            return payload
        except Exception as exc:
            print(f"[Warning] Failed to read sampler cache: {exc}")

    stats: Dict[str, Dict[str, float] | None] = {}
    for sample in dataset.samples:
        image_id = str(sample["image_id"])
        stats[image_id] = read_enh_stat(find_enh_file(enh_root, image_id))

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(cache_path, "w", encoding="utf-8") as handle:
            json.dump(stats, handle, ensure_ascii=False)
    return stats


def build_balanced_low_concentration_weights(
    dataset,
    positive_index: int,
    enh_root: str,
    low_percentile: float = 40.0,
    stat_key: str = "p90",
    low_relative_weight: float = 2.0,
    cache_path: Path | None = None,
) -> torch.DoubleTensor:
    """
    Increase the relative sampling probability of low-concentration positives,
    while normalizing the total positive sampling mass to the negative mass.

    This avoids the old behavior where low-positive oversampling silently
    changed an originally balanced dataset into an approximately 60% positive
    training stream.
    """
    stats = _load_or_build_enh_stats(dataset, enh_root, cache_path)

    positive_values: List[float] = []
    for sample in dataset.samples:
        if int(sample["label"]) != positive_index:
            continue
        stat = stats.get(str(sample["image_id"]))
        if stat is not None and stat_key in stat:
            positive_values.append(float(stat[stat_key]))

    if not positive_values:
        print(
            "[Warning] No valid ENH statistics. Falling back to equal "
            "per-class total sampling mass."
        )
        positive_values = [0.0]
        low_threshold = -float("inf")
    else:
        low_threshold = float(np.percentile(positive_values, low_percentile))

    raw_positive_weights: List[float] = []
    positive_positions: List[int] = []
    negative_positions: List[int] = []
    low_count = 0

    weights = np.ones(len(dataset.samples), dtype=np.float64)
    for idx, sample in enumerate(dataset.samples):
        label = int(sample["label"])
        if label != positive_index:
            negative_positions.append(idx)
            continue

        positive_positions.append(idx)
        stat = stats.get(str(sample["image_id"]))
        is_low = (
            stat is not None
            and stat_key in stat
            and float(stat[stat_key]) <= low_threshold
        )
        relative = low_relative_weight if is_low else 1.0
        if is_low:
            low_count += 1
        raw_positive_weights.append(relative)
        weights[idx] = relative

    if not positive_positions or not negative_positions:
        raise RuntimeError(
            "Balanced sampler requires both positive and negative samples."
        )

    negative_mass = float(len(negative_positions))
    raw_positive_mass = float(np.sum(raw_positive_weights))
    positive_scale = negative_mass / max(raw_positive_mass, 1e-12)
    weights[positive_positions] *= positive_scale

    positive_mass = float(weights[positive_positions].sum())
    negative_mass_after = float(weights[negative_positions].sum())

    print("=" * 80)
    print("Balanced low-concentration sampler")
    print(f"positive={len(positive_positions)}, negative={len(negative_positions)}")
    print(f"low_positive={low_count}")
    print(f"low_threshold({stat_key}, p{low_percentile:g})={low_threshold:.6f}")
    print(f"low_relative_weight={low_relative_weight:.4f}")
    print(f"positive_scale={positive_scale:.6f}")
    print(
        f"positive_mass={positive_mass:.6f}, "
        f"negative_mass={negative_mass_after:.6f}"
    )
    print("=" * 80)

    return torch.as_tensor(weights, dtype=torch.double)


def build_datasets_and_loaders(cfg, class_to_idx):
    try:
        from datasets.methane_voc import MethaneVOCDataset
    except ImportError as exc:
        raise ImportError(
            "Project module datasets.methane_voc is required for training."
        ) from exc
    transform = build_source_transform(cfg.source_size)
    train_dataset = MethaneVOCDataset(
        root_dir=cfg.data_root,
        split=cfg.train_split,
        transform=transform,
        class_to_idx=class_to_idx,
    )
    val_dataset = MethaneVOCDataset(
        root_dir=cfg.data_root,
        split=cfg.val_split,
        transform=transform,
        class_to_idx=class_to_idx,
    )

    sampler_generator = torch.Generator()
    sampler_generator.manual_seed(int(cfg.seed))
    train_generator = torch.Generator()
    train_generator.manual_seed(int(cfg.seed) + 1)
    val_generator = torch.Generator()
    val_generator.manual_seed(int(cfg.seed) + 2)

    sampler = None
    shuffle = True
    if cfg.use_balanced_low_sampler:
        cache_path = None
        if cfg.sampler_cache:
            cache_path = (
                Path(cfg.output_root)
                / "_cache"
                / f"enh_stats_{cfg.train_split}.json"
            )
        weights = build_balanced_low_concentration_weights(
            dataset=train_dataset,
            positive_index=class_to_idx[cfg.positive_class],
            enh_root=cfg.enh_original_root,
            low_percentile=cfg.low_concentration_percentile,
            stat_key=cfg.low_concentration_stat_key,
            low_relative_weight=cfg.low_positive_relative_weight,
            cache_path=cache_path,
        )
        sampler = WeightedRandomSampler(
            weights=weights,
            num_samples=len(weights),
            replacement=True,
            generator=sampler_generator,
        )
        shuffle = False

    common_loader = dict(
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=methane_collate_fn,
        persistent_workers=cfg.num_workers > 0,
        worker_init_fn=seed_worker,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=shuffle,
        sampler=sampler,
        drop_last=True,
        generator=train_generator,
        **common_loader,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        drop_last=False,
        generator=val_generator,
        **common_loader,
    )
    return train_dataset, val_dataset, train_loader, val_loader


def smooth_fill_nodata(
    images: torch.Tensor,
    nodata_masks: torch.Tensor | None,
    kernel_size: int = 9,
) -> torch.Tensor:
    if nodata_masks is None:
        return images
    valid = nodata_masks.float()
    if valid.ndim == 3:
        valid = valid.unsqueeze(1)
    valid_sum = valid.sum(dim=(2, 3), keepdim=True).clamp_min(1.0)
    mean = (images * valid).sum(dim=(2, 3), keepdim=True) / valid_sum
    soft = torch.nn.functional.avg_pool2d(
        valid,
        kernel_size=kernel_size,
        stride=1,
        padding=kernel_size // 2,
    )
    return images * soft + mean * (1.0 - soft)

