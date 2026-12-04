# -*- coding: utf-8 -*-
"""
datasets/methane_pseudo_dataset_dual_v4.py

适配 v5.4 strong/weak/ignore 伪标签的 Dual-Branch SegFormer 数据集。

v5.4 mask 编码：
    0   = background
    1   = strong plume
    2   = weak / low-density plume
    255 = ignore / nodata / uncertain

训练时转换为：
    train_mask: 0 background, 1 foreground, 255 ignore
    weight_map: background=1.0, strong=1.0, weak=weak_fg_weight, ignore=0.0

ENH 三通道：
    [raw_norm, local_anomaly, valid_mask]
"""

from pathlib import Path

import cv2
import numpy as np
import rasterio
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class MethanePseudoDualDatasetV4(Dataset):
    def __init__(
        self,
        data_root,
        split_file,
        pseudo_mask_dir,
        enh_root,
        image_size=128,
        ignore_index=255,
        use_nodata_ignore=True,
        mask_mode="pseudo",
        anomaly_kernel=31,
        weak_fg_weight=0.5,
    ):
        super().__init__()

        self.data_root = Path(data_root)
        self.image_root = self.data_root / "JPEGImages"
        self.nodata_root = self.data_root / "nodata_masks"
        self.pseudo_mask_dir = Path(pseudo_mask_dir)
        self.enh_root = Path(enh_root)

        self.image_size = image_size
        self.ignore_index = ignore_index
        self.use_nodata_ignore = use_nodata_ignore
        self.mask_mode = mask_mode
        self.anomaly_kernel = anomaly_kernel
        self.weak_fg_weight = weak_fg_weight

        self.image_exts = [
            ".jpg", ".jpeg", ".png", ".tif", ".tiff",
            ".JPG", ".JPEG", ".PNG", ".TIF", ".TIFF",
        ]

        with open(split_file, "r", encoding="utf-8") as f:
            self.image_ids = [
                Path(line.strip().split()[0]).stem
                for line in f.readlines()
                if line.strip()
            ]

        self.rgb_transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

        print("=" * 80)
        print("MethanePseudoDualDatasetV4")
        print(f"data_root: {self.data_root}")
        print(f"image_root: {self.image_root}")
        print(f"enh_root: {self.enh_root}")
        print(f"mask_dir: {self.pseudo_mask_dir}")
        print(f"split_file: {split_file}")
        print(f"num_samples: {len(self.image_ids)}")
        print(f"mask_mode: {self.mask_mode}")
        print(f"weak_fg_weight: {self.weak_fg_weight}")
        print("=" * 80)

    def find_file(self, root, image_id):
        root = Path(root)
        image_id = Path(str(image_id)).stem

        for ext in self.image_exts:
            path = root / f"{image_id}{ext}"
            if path.exists():
                return path

        for ext in self.image_exts:
            matches = sorted(root.glob(f"*{image_id}*{ext}"))
            if len(matches) > 0:
                return matches[0]

        return None

    def __len__(self):
        return len(self.image_ids)

    def _load_mask(self, mask_path):
        raw_mask = np.array(Image.open(mask_path)).astype(np.uint8)

        raw_mask = cv2.resize(
            raw_mask,
            (self.image_size, self.image_size),
            interpolation=cv2.INTER_NEAREST,
        )

        if self.mask_mode == "gt":
            train_mask = (raw_mask > 0).astype(np.int64)
            weight_map = np.ones_like(raw_mask, dtype=np.float32)
            weight_map[train_mask == 1] = 1.0
        else:
            train_mask = np.zeros_like(raw_mask, dtype=np.int64)
            train_mask[raw_mask == 1] = 1
            train_mask[raw_mask == 2] = 1
            train_mask[raw_mask == self.ignore_index] = self.ignore_index

            weight_map = np.ones_like(raw_mask, dtype=np.float32)
            weight_map[raw_mask == 1] = 1.0
            weight_map[raw_mask == 2] = float(self.weak_fg_weight)
            weight_map[raw_mask == self.ignore_index] = 0.0

        return train_mask, weight_map, raw_mask

    def _percentile_normalize(self, arr, valid_mask, p_low=1, p_high=99):
        arr = arr.astype(np.float32)
        out = np.zeros_like(arr, dtype=np.float32)

        values = arr[valid_mask & np.isfinite(arr)]
        if values.size == 0:
            return out

        vmin = np.percentile(values, p_low)
        vmax = np.percentile(values, p_high)
        out = (arr - vmin) / max(vmax - vmin, 1e-6)
        out = np.clip(out, 0, 1)
        out[~valid_mask] = 0
        return out.astype(np.float32)

    def _compute_local_anomaly(self, enh_norm, valid_mask):
        kernel = self.anomaly_kernel
        if kernel % 2 == 0:
            kernel += 1

        filled = enh_norm.copy()
        fill_value = np.median(enh_norm[valid_mask]) if valid_mask.any() else 0.0
        filled[~valid_mask] = fill_value

        local_bg = cv2.medianBlur(
            np.uint8(filled * 255),
            kernel,
        ).astype(np.float32) / 255.0

        anomaly = enh_norm - local_bg
        anomaly[anomaly < 0] = 0
        anomaly[~valid_mask] = 0
        anomaly = self._percentile_normalize(anomaly, valid_mask, p_low=1, p_high=99)
        return anomaly.astype(np.float32)

    def _load_enh_tensor(self, image_id):
        enh_path = self.find_file(self.enh_root, image_id)
        if enh_path is None:
            raise FileNotFoundError(f"未找到 ENH: {image_id}")

        with rasterio.open(enh_path) as src:
            enh = src.read(1).astype(np.float32)
            nodata = src.nodata

        enh = cv2.resize(enh, (self.image_size, self.image_size), interpolation=cv2.INTER_LINEAR)
        valid_mask = np.isfinite(enh)
        if nodata is not None:
            valid_mask = valid_mask & (enh != nodata)

        raw_norm = self._percentile_normalize(enh, valid_mask, p_low=1, p_high=99)
        local_anomaly = self._compute_local_anomaly(raw_norm, valid_mask)
        valid_float = valid_mask.astype(np.float32)

        enh_3ch = np.stack([raw_norm, local_anomaly, valid_float], axis=0).astype(np.float32)
        return torch.from_numpy(enh_3ch).float(), valid_mask

    def __getitem__(self, index):
        image_id = self.image_ids[index]

        image_path = self.find_file(self.image_root, image_id)
        if image_path is None:
            raise FileNotFoundError(f"未找到影像: {image_id}")

        mask_path = self.pseudo_mask_dir / f"{image_id}.png"
        if not mask_path.exists():
            found = self.find_file(self.pseudo_mask_dir, image_id)
            if found is None:
                raise FileNotFoundError(f"未找到标签: {mask_path}")
            mask_path = found

        image = Image.open(image_path).convert("RGB")
        image = self.rgb_transform(image)

        mask_out, weight_map, raw_mask = self._load_mask(mask_path)
        enh_tensor, enh_valid_mask = self._load_enh_tensor(image_id)

        if self.use_nodata_ignore:
            nodata_path = self.find_file(self.nodata_root, image_id)
            if nodata_path is not None:
                nodata = cv2.imread(str(nodata_path), cv2.IMREAD_GRAYSCALE)
                nodata = cv2.resize(nodata, (self.image_size, self.image_size), interpolation=cv2.INTER_NEAREST)
                mask_out[nodata == 0] = self.ignore_index
                weight_map[nodata == 0] = 0.0

            mask_out[~enh_valid_mask] = self.ignore_index
            weight_map[~enh_valid_mask] = 0.0

        return {
            "image": image,
            "enh": enh_tensor,
            "mask": torch.from_numpy(mask_out).long(),
            "weight": torch.from_numpy(weight_map).float(),
            "raw_mask": torch.from_numpy(raw_mask).long(),
            "image_id": image_id,
        }
