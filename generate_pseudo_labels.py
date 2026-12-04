# -*- coding: utf-8 -*-
"""
cam_to_mask_task_adapted_gate_v5_2_physics_v16_optimized_v2.py

适配：
    train_adapted_physics_v5_dataset_enh.py
    generate_cam_task_adapted_v2.py

v5.2 相比 v5.1 的主要修改：
0. 修复 valid_pixels 未定义问题。
1. 彻底去除 prompt_confidence 对整幅图像的一票否决；prompt_conf 只用于记录和分析。
2. Gate 仅由 plume_prob 决定，避免 plume_prob 很高但 prompt_conf 低时被误判为 uncertain_bg。
3. 放松 strong / weak / low / ranking 阈值，先解决 S=0、W=0 的问题。
4. 放松 negative filter，避免 negative CAM 过强导致真实羽流区域被删除。
5. 保留 soft coverage 参与 physics_score，binary coverage 只用于逻辑约束。
6. 扩展 debug csv，增加 physics_score、coverage、negative ratio 等字段，方便定位过滤环节。

v5 相比 v4 的主要修改：
1. 主输入从旧版 enh_refined_highres 改为新版 physics_refined_highres。
2. 使用 dynamic_prompt_highres、suppressed_highres、negative_highres、coverage_map、ranking_map。
3. 新增 Physics Score：
       physics_score = physics_cam + coverage_map + ranking_map + low_density_cam
   与训练阶段 ENH Coverage Loss / ENH Ranking Loss 对齐。
4. 新增 Negative CAM Filter：
       negative_highres 高响应区域不允许作为前景，可进入 ignore。
5. 新增 Prompt Confidence Gate：
       使用 prompt_weights 判断 Dynamic Prompt 是否稳定。
6. 重写 Strong / Weak / Low Density 分支：
       strong: physics_score + ranking + coverage/anomaly
       weak:   从 strong 附近扩展，受 ranking 和 negative 约束
       low:    使用 low_density_refined_highres，组件质量筛选
7. 保留 v4 的 certain_bg / uncertain_bg / possible_plume / confident_plume gate、
   ignore band、nodata boundary、component filtering 和 debug csv。


V16 optimized 主要修改：
1. 路径适配 V16_B_pairwise_w0001 / seed_42 CAM 输出。
2. 读取 VOC XML 图像级标签；已知负样本有效区强制置 0，NoData 置 255。
3. 增加可选二值训练掩码输出：标签 2 合并为标签 1。
4. 增加输入数组有限值清理、CAM 文件格式检查和更完整的统计日志。
5. 保留原有 Gate、Physics Score、Strong/Weak/Low、Negative Filter 与 Promotion 逻辑。

V16 optimized v2 针对上一版评估结果的修改：
1. 对已知正样本增加“空预测安全回退”，只生成小面积高置信 weak 种子。
2. 将 Ignore 边界中与已有前景连通且物理证据充分的像素恢复为 weak。
3. 对 negative soft 冲突增加高物理置信度覆盖，negative hard 仍不可覆盖。
4. 适度放宽低浓度小组件面积，同时提高组件质量要求，减少无约束扩张。
5. 增加 fallback / ignore recovery 调试字段，便于定位 Recall 与 Precision 的变化。

输出 mask 标签：
    0   = confident background
    1   = strong plume core
    2   = weak plume / low-density candidate
    255 = ignore / invalid / uncertain
"""

import argparse
import json
import os
import csv
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm


# =====================================================
# 1. Config
# =====================================================

DATA_ROOT = ""

SPLIT_NAME = "val"
SPLIT_FILE = ""

ROOT_DIR = ""

CAM_ROOT = ""
CAM_DIR = ""

IMAGE_DIR = ""

SAVE_ROOT = ""
SAVE_MASK_DIR = ""
SAVE_BINARY_MASK_DIR = ""
SAVE_DEBUG_DIR = ""
SAVE_VIS_DIR = ""

IMAGE_EXTS = [
    ".jpg", ".jpeg", ".png", ".tif", ".tiff",
    ".JPG", ".JPEG", ".PNG", ".TIF", ".TIFF",
]

IGNORE_INDEX = 255
POSITIVE_CLASS = "methane plume"

# 已知图像级负样本：有效像素直接标为背景，NoData 保持 Ignore。
FORCE_KNOWN_NEGATIVE_EMPTY = True
STRICT_XML_LABEL = True

# 额外保存二值训练掩码：0=背景，1=羽流（原 1/2 合并），255=Ignore。
SAVE_BINARY_MASK = True


# =====================================================
# 2. Input keys from generate_cam_task_adapted_v2.py
# =====================================================

CAM_KEY_PHYSICS = "physics_refined_highres"
CAM_KEY_DYNAMIC = "dynamic_prompt_highres"
CAM_KEY_SUPPRESSED = "suppressed_highres"
CAM_KEY_LOW = "low_density_refined_highres"
CAM_KEY_NEGATIVE = "negative_highres"
CAM_KEY_COVERAGE = "coverage_map"
CAM_KEY_RANKING = "ranking_map"
CAM_KEY_ANOMALY = "anomaly"
CAM_KEY_ANOMALY_LOW = "anomaly_low"
CAM_KEY_VALID = "valid_mask"


# =====================================================
# 3. Gate settings
# =====================================================

CERTAIN_BG_PROB_THR = 0.30
UNCERTAIN_PROB_THR = 0.45
CONFIDENT_PROB_THR = 0.65

USE_PROMPT_CONFIDENCE_GATE = True
PROMPT_CONF_LOW_THR = 0.28
PROMPT_CONF_WEAK_THR = 0.36
PROMPT_CONF_HIGH_THR = 0.50

UNCERTAIN_IGNORE_SCORE_THR = 0.30
UNCERTAIN_IGNORE_ANOMALY_PERCENTILE = 88
UNCERTAIN_IGNORE_MAX_AREA_RATIO = 0.020


# =====================================================
# 4. Physics score settings
# =====================================================

USE_PHYSICS_SCORE = True
PHYSICS_CAM_WEIGHT = 0.55
PHYSICS_COVERAGE_WEIGHT = 0.18
PHYSICS_RANKING_WEIGHT = 0.17
PHYSICS_LOW_WEIGHT = 0.10

LOW_CAM_SCORE_WEIGHT = 0.60
LOW_RANKING_SCORE_WEIGHT = 0.25
LOW_ANOMALY_SCORE_WEIGHT = 0.15

USE_NEGATIVE_FILTER = True
NEGATIVE_HARD_THR = 0.92
NEGATIVE_SOFT_THR = 0.80
NEGATIVE_IGNORE_THR = 0.88

STRONG_SCORE_THR = 0.42
WEAK_SCORE_THR = 0.24
LOW_SCORE_THR_CONFIDENT = 0.20
LOW_SCORE_THR_POSSIBLE = 0.24

MIN_RANKING_FOR_STRONG = 0.05
MIN_RANKING_FOR_WEAK = 0.03
MIN_RANKING_FOR_LOW = 0.03

MIN_COVERAGE_OR_ANOMALY_FOR_STRONG = True
MIN_COVERAGE_OR_ANOMALY_FOR_LOW = True


# =====================================================
# 5. Component / area settings
# =====================================================

MIN_CORE_AREA = 8
MIN_WEAK_AREA = 8
MIN_LOW_AREA = 4

MAX_COMPONENT_AREA_RATIO = 0.10

WEAK_CONNECT_DILATE_ITER = 1

POSSIBLE_MAX_GROW_TO_CORE_RATIO = 0.90
CONFIDENT_MAX_GROW_TO_CORE_RATIO = 1.70

POSSIBLE_LOW_MAX_AREA_RATIO = 0.020
CONFIDENT_LOW_MAX_AREA_RATIO = 0.050

POSSIBLE_LOW_MAX_COMPONENTS = 6
CONFIDENT_LOW_MAX_COMPONENTS = 12

LOW_COMPONENT_MIN_MEAN_SCORE = 0.15
LOW_COMPONENT_MIN_PEAK_SCORE = 0.24
LOW_COMPONENT_MAX_EXTENT_FOR_LARGE = 0.92
LOW_COMPONENT_LARGE_AREA = 160


# =====================================================
# 6. Anomaly / ignore / nodata settings
# =====================================================

ANOMALY_PERCENTILE = 85
LOW_ANOMALY_PERCENTILE_CONFIDENT = 72
LOW_ANOMALY_PERCENTILE_POSSIBLE = 82

USE_NODATA_BOUNDARY_SUPPRESSION = True
NODATA_BOUNDARY_WIDTH = 5

USE_IGNORE_BAND = True
IGNORE_DILATE_ITER = 1

USE_IGNORE_FOR_UNCERTAIN = True
MAX_IGNORE_AREA_RATIO = 0.15

# =========================
# v5.4 Weak-to-Strong Promotion
# 只改变 strong/weak 标签分配，不改变前景总面积
# =========================

USE_WEAK_TO_STRONG_PROMOTION = True

PROMOTE_PHYSICS_THR = 0.70
PROMOTE_RANKING_THR = 0.10
PROMOTE_ANOMALY_PERCENTILE = 80

PROMOTE_TOP_PERCENT = 25.0
PROMOTE_MIN_AREA = 4
PROMOTE_MAX_AREA_RATIO = 0.05

PROMOTE_REQUIRE_COVERAGE_OR_ANOMALY = True


# =====================================================
# 6.1 V16 optimized v2: reliable recall recovery
# =====================================================

# 高物理证据允许覆盖 negative soft，但始终不能覆盖 negative hard。
USE_NEGATIVE_SOFT_OVERRIDE = True
NEGATIVE_OVERRIDE_PHYSICS_THR = 0.72
NEGATIVE_OVERRIDE_RANKING_THR = 0.10

# 将前景周围 Ignore 中的高置信像素恢复为 weak。
USE_IGNORE_TO_WEAK_RECOVERY = True
RECOVER_PHYSICS_THR = 0.40
RECOVER_RANKING_THR = 0.05
RECOVER_LOW_SCORE_THR = 0.32
RECOVER_ANOMALY_PERCENTILE = 72
RECOVER_CONNECT_DILATE_ITER = 2
RECOVER_MIN_AREA = 3
RECOVER_MAX_TO_FG_RATIO = 0.35
RECOVER_MAX_AREA_RATIO = 0.020

# 已知正样本没有任何前景时，生成小面积高置信 weak 种子。
USE_POSITIVE_EMPTY_FALLBACK = True
EMPTY_FALLBACK_SCORE_THR = 0.50
EMPTY_FALLBACK_QUANTILE = 98.5
EMPTY_FALLBACK_RANKING_THR = 0.05
EMPTY_FALLBACK_ANOMALY_PERCENTILE = 78
EMPTY_FALLBACK_MIN_AREA = 3
EMPTY_FALLBACK_MAX_AREA_RATIO = 0.015
EMPTY_FALLBACK_MAX_COMPONENTS = 3
EMPTY_FALLBACK_POINT_MIN_SCORE = 0.62
EMPTY_FALLBACK_POINT_RADIUS = 1


# =====================================================
# 7. Utils
# =====================================================

def load_split(split_file):
    image_ids = []
    with open(split_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                image_ids.append(Path(line.split()[0]).stem)
    return image_ids


def get_image_level_label(data_root, image_id, positive_class=POSITIVE_CLASS):
    """读取 VOC XML 图像级标签。返回 1=正样本，0=负样本，None=XML 缺失。"""
    xml_path = Path(data_root) / "Annotations" / f"{Path(str(image_id)).stem}.xml"
    if not xml_path.exists():
        if STRICT_XML_LABEL:
            raise FileNotFoundError(f"Annotation XML not found: {xml_path}")
        return None

    try:
        root = ET.parse(str(xml_path)).getroot()
    except ET.ParseError as exc:
        raise RuntimeError(f"Invalid XML: {xml_path}") from exc

    names = {
        (obj.findtext("name") or "").strip().lower()
        for obj in root.findall("object")
    }
    return int(positive_class.strip().lower() in names)


def sanitize_float_map(arr, name):
    """将输入转换为 float32，并清理 NaN/Inf，避免 percentile 与连通域异常。"""
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2D, got shape={arr.shape}")
    return np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0).astype(np.float32)


def save_binary_mask(mask, save_path):
    binary = np.zeros_like(mask, dtype=np.uint8)
    binary[(mask == 1) | (mask == 2)] = 1
    binary[mask == IGNORE_INDEX] = IGNORE_INDEX
    Image.fromarray(binary, mode="L").save(save_path)


def build_known_negative_result(data):
    """已知负样本：有效区全部背景，无效区 Ignore。"""
    reference = safe_get(data, CAM_KEY_PHYSICS, None)
    if reference is None:
        reference = safe_get(data, CAM_KEY_DYNAMIC, None)
    if reference is None:
        reference = safe_get(data, "attn_highres", None)
    if reference is None:
        raise KeyError("Known negative CAM file has no usable reference map.")

    reference = sanitize_float_map(reference, "reference_cam")
    valid_mask = safe_get(data, CAM_KEY_VALID, np.ones_like(reference, dtype=bool))
    valid_mask = np.asarray(valid_mask).astype(bool)
    if valid_mask.shape != reference.shape:
        valid_mask = resize_like(
            valid_mask.astype(np.uint8),
            reference.shape,
            cv2.INTER_NEAREST,
        ).astype(bool)

    mask = np.zeros(reference.shape, dtype=np.uint8)
    mask[~valid_mask] = IGNORE_INDEX
    strong = np.zeros_like(mask, dtype=np.uint8)
    weak = np.zeros_like(mask, dtype=np.uint8)
    low = np.zeros_like(mask, dtype=np.uint8)
    physics_score = np.zeros(reference.shape, dtype=np.float32)

    valid_pixels = max(int(valid_mask.sum()), 1)
    ignore_area = int((~valid_mask).sum())
    debug = {
        "plume_prob": float(data.get("plume_prob", 0.0)),
        "prompt_conf": float(get_prompt_confidence(data)[0]),
        "prompt_margin": float(get_prompt_confidence(data)[1]),
        "gate": "known_negative",
        "gate_reason": "image_level_negative_label",
        "gated_negative": 1,
        "allow_foreground": 0,
        "anomaly_thr": -1.0,
        "low_anomaly_thr": -1.0,
        "low_anomaly_percentile": -1,
        "low_score_thr": -1.0,
        "core_ratio": 0.0,
        "raw_strong_area": 0,
        "raw_weak_grow_area": 0,
        "weak_grow_limited_area": 0,
        "raw_low_seed_area": 0,
        "low_seed_limited_area": 0,
        "raw_low_component_count": 0,
        "kept_low_component_count": 0,
        "low_area_limit": 0,
        "negative_hard_area": 0,
        "negative_soft_area": 0,
        "negative_ignore_area": 0,
        "strong_area": 0,
        "weak_grow_area": 0,
        "low_seed_area": 0,
        "promote_candidate_area": 0,
        "promoted_strong_area": 0,
        "final_fg_area": 0,
        "final_area_ratio": 0.0,
        "ignore_area": ignore_area,
        "ignore_area_ratio": float(ignore_area) / max(mask.size, 1),
        "final_area_from_components": 0,
        "physics_score_max": 0.0,
        "physics_score_mean": 0.0,
        "coverage_area": 0,
        "ranking_mean": 0.0,
        "negative_hard_ratio": 0.0,
        "negative_soft_ratio": 0.0,
        "valid_pixels": valid_pixels,
    }
    return mask, strong, weak, low, physics_score, debug


def find_file(root, image_id, exts=IMAGE_EXTS):
    root = Path(root)
    image_id = Path(str(image_id)).stem

    for ext in exts:
        p = root / f"{image_id}{ext}"
        if p.exists():
            return p

    return None


def normalize_valid_area(arr, valid_mask, p_low=1, p_high=99):
    arr = arr.astype(np.float32)
    valid_mask = valid_mask.astype(bool)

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


def safe_get(data, key, fallback=None):
    return data[key] if key in data else fallback


def resize_like(arr, target_shape, interpolation=cv2.INTER_LINEAR):
    if arr.shape == target_shape:
        return arr
    h, w = target_shape
    return cv2.resize(arr, (w, h), interpolation=interpolation)


def build_nodata_boundary(valid_mask, width=5):
    valid = valid_mask.astype(np.uint8)
    kernel = np.ones((width, width), np.uint8)

    dilated = cv2.dilate(valid, kernel, iterations=1)
    eroded = cv2.erode(valid, kernel, iterations=1)

    boundary = (dilated - eroded) > 0
    return boundary


def filter_components(mask, min_area=8, max_area_ratio=0.10):
    mask = mask.astype(np.uint8)

    if mask.sum() == 0:
        return np.zeros_like(mask, dtype=np.uint8)

    h, w = mask.shape
    max_area = h * w * max_area_ratio

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = np.zeros_like(mask, dtype=np.uint8)

    for i in range(1, num_labels):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        if area > max_area:
            continue
        out[labels == i] = 1

    return out.astype(np.uint8)


def cap_mask_area(mask, score_map, max_area_ratio):
    mask = mask.astype(np.uint8)

    if mask.sum() == 0:
        return np.zeros_like(mask, dtype=np.uint8)

    h, w = mask.shape
    max_pixels = int(h * w * max_area_ratio)

    if max_pixels <= 0:
        return np.zeros_like(mask, dtype=np.uint8)

    if int(mask.sum()) <= max_pixels:
        return mask

    scores = score_map.astype(np.float32).copy()
    scores[mask == 0] = -1.0

    flat = scores.reshape(-1)
    keep = np.argpartition(flat, -max_pixels)[-max_pixels:]

    out = np.zeros_like(flat, dtype=np.uint8)
    out[keep] = 1

    return out.reshape(mask.shape).astype(np.uint8)


def keep_weak_near_core(weak_mask, core_mask, min_area=8, dilate_iter=1):
    weak_mask = weak_mask.astype(np.uint8)
    core_mask = core_mask.astype(np.uint8)

    if weak_mask.sum() == 0 or core_mask.sum() == 0:
        return np.zeros_like(weak_mask, dtype=np.uint8)

    kernel = np.ones((3, 3), dtype=np.uint8)
    core_support = cv2.dilate(core_mask, kernel, iterations=dilate_iter).astype(bool)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(weak_mask, connectivity=8)
    keep = np.zeros_like(weak_mask, dtype=np.uint8)

    for i in range(1, num_labels):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_area:
            continue

        comp = labels == i
        if np.logical_and(comp, core_support).any():
            keep[comp] = 1

    return keep.astype(np.uint8)


def limit_grow_area_by_gate(strong, weak, score_map, gate):
    strong = strong.astype(np.uint8)
    weak = weak.astype(np.uint8)

    if strong.sum() == 0 or weak.sum() == 0:
        return np.zeros_like(weak, dtype=np.uint8)

    ratio = POSSIBLE_MAX_GROW_TO_CORE_RATIO if gate == "possible_plume" else CONFIDENT_MAX_GROW_TO_CORE_RATIO
    max_weak_pixels = int(strong.sum() * ratio)

    if max_weak_pixels <= 0:
        return np.zeros_like(weak, dtype=np.uint8)

    if weak.sum() <= max_weak_pixels:
        return weak

    score = score_map.astype(np.float32).copy()
    score[weak == 0] = -1.0

    flat = score.reshape(-1)
    keep = np.argpartition(flat, -max_weak_pixels)[-max_weak_pixels:]

    out = np.zeros_like(flat, dtype=np.uint8)
    out[keep] = 1

    return out.reshape(weak.shape).astype(np.uint8)


def cap_ignore_area(mask, score_map, valid_mask, max_ignore_ratio=0.15):
    out = mask.copy()

    valid_ignore = (out == IGNORE_INDEX) & valid_mask
    invalid_ignore = (~valid_mask)

    h, w = out.shape
    max_ignore_pixels = int(h * w * max_ignore_ratio)

    if valid_ignore.sum() <= max_ignore_pixels:
        return out

    score = score_map.astype(np.float32).copy()
    score[~valid_ignore] = -1.0

    flat = score.reshape(-1)
    keep = np.argpartition(flat, -max_ignore_pixels)[-max_ignore_pixels:]

    new_valid_ignore = np.zeros_like(flat, dtype=np.uint8)
    new_valid_ignore[keep] = 1
    new_valid_ignore = new_valid_ignore.reshape(out.shape).astype(bool)

    out[valid_ignore] = 0
    out[new_valid_ignore] = IGNORE_INDEX
    out[invalid_ignore] = IGNORE_INDEX

    return out


def overlay_mask(image_path, mask, save_path, alpha=0.45):
    image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if image is None:
        return

    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.ndim == 3 and image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)

    if image.dtype != np.uint8:
        img = image.astype(np.float32)
        valid = np.isfinite(img)
        if valid.any():
            p2 = np.percentile(img[valid], 2)
            p98 = np.percentile(img[valid], 98)
            img = np.clip(img, p2, p98)
            img = (img - p2) / max(p98 - p2, 1e-6)
            image = np.uint8(img * 255)
        else:
            image = np.zeros_like(image, dtype=np.uint8)

    if image.shape[:2] != mask.shape:
        image = cv2.resize(image, (mask.shape[1], mask.shape[0]), interpolation=cv2.INTER_LINEAR)

    overlay = image.copy()

    overlay[mask == 1] = (0, 0, 255)
    overlay[mask == 2] = (0, 255, 255)
    overlay[mask == IGNORE_INDEX] = (180, 180, 180)

    vis = cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0)
    cv2.imwrite(str(save_path), vis)


def save_mask(mask, save_path):
    Image.fromarray(mask.astype(np.uint8), mode="L").save(save_path)


def keep_best_components(mask, score_map, min_area, max_area_ratio, max_components):
    """按组件最高/平均分保留少量高质量组件。"""
    mask = mask.astype(np.uint8)
    if mask.sum() == 0:
        return np.zeros_like(mask, dtype=np.uint8)

    h, w = mask.shape
    max_total_area = max(1, int(h * w * max_area_ratio))
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    components = []

    for i in range(1, num_labels):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        comp = labels == i
        values = score_map[comp]
        if values.size == 0:
            continue
        mean_score = float(values.mean())
        peak_score = float(values.max())
        quality = 0.65 * mean_score + 0.35 * peak_score
        components.append((quality, area, i))

    components.sort(reverse=True, key=lambda item: item[0])
    out = np.zeros_like(mask, dtype=np.uint8)
    used_area = 0
    kept = 0

    for _, area, label_id in components:
        if kept >= max_components:
            break
        if used_area + area > max_total_area:
            continue
        out[labels == label_id] = 1
        used_area += area
        kept += 1

    return out


def recover_ignore_to_weak(
    mask,
    physics_score,
    low_score,
    ranking_map,
    anomaly_low,
    valid_mask,
    nodata_boundary,
    negative_soft,
    negative_hard,
):
    """只恢复与已有前景相邻、物理证据充分的 Ignore 像素。"""
    if not USE_IGNORE_TO_WEAK_RECOVERY:
        return mask, 0, 0

    out = mask.copy()
    fg = ((out == 1) | (out == 2)) & valid_mask
    if fg.sum() == 0:
        return out, 0, 0

    values = anomaly_low[valid_mask]
    anomaly_thr = (
        float(np.percentile(values, RECOVER_ANOMALY_PERCENTILE))
        if values.size > 0 else 1.0
    )

    kernel = np.ones((3, 3), dtype=np.uint8)
    near_fg = cv2.dilate(
        fg.astype(np.uint8), kernel, iterations=RECOVER_CONNECT_DILATE_ITER
    ).astype(bool)

    high_physics = physics_score >= RECOVER_PHYSICS_THR
    low_support = (low_score >= RECOVER_LOW_SCORE_THR) | (anomaly_low >= anomaly_thr)
    negative_ok = (~negative_soft) | (
        USE_NEGATIVE_SOFT_OVERRIDE
        & (physics_score >= NEGATIVE_OVERRIDE_PHYSICS_THR)
        & (ranking_map >= NEGATIVE_OVERRIDE_RANKING_THR)
    )

    candidate = (
        (out == IGNORE_INDEX)
        & near_fg
        & high_physics
        & (ranking_map >= RECOVER_RANKING_THR)
        & low_support
        & valid_mask
        & (~nodata_boundary)
        & negative_ok
        & (~negative_hard)
    )

    candidate_area = int(candidate.sum())
    if candidate_area == 0:
        return out, 0, 0

    candidate = filter_components(
        candidate.astype(np.uint8),
        min_area=RECOVER_MIN_AREA,
        max_area_ratio=RECOVER_MAX_AREA_RATIO,
    )

    max_by_fg = max(1, int(fg.sum() * RECOVER_MAX_TO_FG_RATIO))
    max_by_image = max(1, int(mask.size * RECOVER_MAX_AREA_RATIO))
    max_pixels = min(max_by_fg, max_by_image)

    if int(candidate.sum()) > max_pixels:
        score = 0.60 * physics_score + 0.25 * low_score + 0.15 * anomaly_low
        score = score.astype(np.float32).copy()
        score[candidate == 0] = -1.0
        flat = score.reshape(-1)
        keep = np.argpartition(flat, -max_pixels)[-max_pixels:]
        selected = np.zeros_like(flat, dtype=np.uint8)
        selected[keep] = 1
        candidate = selected.reshape(mask.shape)

    out[candidate > 0] = 2
    return out, candidate_area, int((candidate > 0).sum())


def build_positive_empty_fallback(
    physics_score,
    low_score,
    ranking_map,
    anomaly_low,
    coverage_map,
    valid_mask,
    nodata_boundary,
    negative_hard,
):
    """已知正样本为空时，仅选择少量高置信 weak 区域。"""
    empty = np.zeros_like(valid_mask, dtype=np.uint8)
    if not USE_POSITIVE_EMPTY_FALLBACK or not valid_mask.any():
        return empty, 0, 0, 0.0

    combined = normalize_valid_area(
        0.55 * physics_score
        + 0.20 * low_score
        + 0.15 * ranking_map
        + 0.10 * anomaly_low,
        valid_mask,
        1,
        99,
    )

    valid_values = combined[valid_mask]
    quantile_thr = (
        float(np.percentile(valid_values, EMPTY_FALLBACK_QUANTILE))
        if valid_values.size > 0 else 1.0
    )
    score_thr = max(EMPTY_FALLBACK_SCORE_THR, quantile_thr)

    anomaly_values = anomaly_low[valid_mask]
    anomaly_thr = (
        float(np.percentile(anomaly_values, EMPTY_FALLBACK_ANOMALY_PERCENTILE))
        if anomaly_values.size > 0 else 1.0
    )

    candidate = (
        (combined >= score_thr)
        & (ranking_map >= EMPTY_FALLBACK_RANKING_THR)
        & ((coverage_map > 0) | (anomaly_low >= anomaly_thr))
        & valid_mask
        & (~nodata_boundary)
        & (~negative_hard)
    )
    candidate_area = int(candidate.sum())

    selected = keep_best_components(
        candidate.astype(np.uint8),
        score_map=combined,
        min_area=EMPTY_FALLBACK_MIN_AREA,
        max_area_ratio=EMPTY_FALLBACK_MAX_AREA_RATIO,
        max_components=EMPTY_FALLBACK_MAX_COMPONENTS,
    )

    # 极小/细长羽流可能在组件过滤后为空，保留一个受约束的局部点种子。
    if selected.sum() == 0:
        allowed = (
            valid_mask
            & (~nodata_boundary)
            & (~negative_hard)
            & (ranking_map >= EMPTY_FALLBACK_RANKING_THR)
        )
        if allowed.any():
            masked_score = combined.copy()
            masked_score[~allowed] = -1.0
            flat_idx = int(np.argmax(masked_score))
            peak = float(masked_score.reshape(-1)[flat_idx])
            if peak >= EMPTY_FALLBACK_POINT_MIN_SCORE:
                y, x = np.unravel_index(flat_idx, combined.shape)
                r = int(EMPTY_FALLBACK_POINT_RADIUS)
                y0, y1 = max(0, y - r), min(combined.shape[0], y + r + 1)
                x0, x1 = max(0, x - r), min(combined.shape[1], x + r + 1)
                local = allowed[y0:y1, x0:x1]
                selected[y0:y1, x0:x1][local] = 1

    return selected.astype(np.uint8), candidate_area, int(selected.sum()), score_thr


# =====================================================
# 8. Physics / gate functions
# =====================================================

def get_prompt_confidence(data):
    weights = data.get("prompt_weights", None)
    similarities = data.get("prompt_similarities", None)

    if weights is None:
        # v5.2: 旧 CAM 文件可能没有 prompt_weights，不能默认认为 prompt 高置信。
        return 0.5, 0.0

    weights = np.asarray(weights, dtype=np.float32)
    if weights.size == 0:
        return 0.0, 0.0

    max_weight = float(np.max(weights))

    if similarities is not None:
        sims = np.asarray(similarities, dtype=np.float32)
        if sims.size >= 2:
            sorted_sims = np.sort(sims)[::-1]
            sim_margin = float(sorted_sims[0] - sorted_sims[1])
        else:
            sim_margin = 0.0
    else:
        sim_margin = 0.0

    return max_weight, sim_margin

def promote_weak_to_strong(
    mask,
    physics_score,
    ranking_map,
    coverage_map,
    anomaly,
    valid_mask,
    negative_hard,
):
    """
    v5.4:
    不新增前景区域，只从已有 weak/low(mask==2) 中挑选最可靠部分提升为 strong(mask==1)。

    这样不会改变 pred_fg = (mask==1 or mask==2)，
    所以 fg Dice / Recall / Sample Hit 理论上基本不变，
    但 strong Dice / strong Recall 会提高。
    """

    if not USE_WEAK_TO_STRONG_PROMOTION:
        return mask, 0, 0

    out = mask.copy()

    weak_region = (out == 2) & valid_mask & (~negative_hard)

    if weak_region.sum() == 0:
        return out, 0, 0

    anomaly_values = anomaly[weak_region]

    if anomaly_values.size == 0:
        anomaly_thr = 1.0
    else:
        anomaly_thr = float(np.percentile(anomaly_values, PROMOTE_ANOMALY_PERCENTILE))

    base_candidate = (
        weak_region
        & (physics_score >= PROMOTE_PHYSICS_THR)
        & (ranking_map >= PROMOTE_RANKING_THR)
    )

    if PROMOTE_REQUIRE_COVERAGE_OR_ANOMALY:
        base_candidate = base_candidate & (
            (coverage_map > 0)
            | (anomaly >= anomaly_thr)
        )

    if base_candidate.sum() == 0:
        return out, 0, 0

    # 在 candidate 内只保留 physics_score 前 PROMOTE_TOP_PERCENT%
    values = physics_score[base_candidate]

    if values.size == 0:
        return out, 0, 0

    thr = np.percentile(
        values,
        100.0 - PROMOTE_TOP_PERCENT,
    )

    promote_candidate = base_candidate & (physics_score >= thr)

    promote_candidate = filter_components(
        promote_candidate.astype(np.uint8),
        min_area=PROMOTE_MIN_AREA,
        max_area_ratio=PROMOTE_MAX_AREA_RATIO,
    ).astype(bool)

    promoted_area = int(promote_candidate.sum())

    if promoted_area > 0:
        out[promote_candidate] = 1

    return out, int(base_candidate.sum()), promoted_area

def decide_gate_v5(plume_prob, prompt_conf):
    """
    v5.2 Gate:
    只使用 plume_prob 判断图像级类别。
    prompt_conf 只记录到 debug，不再作为整图一票否决。

    原因：
    Dynamic Prompt 的 softmax 权重通常会分散在多个合理 prompt 上，
    最大 prompt_weight 低不等价于没有羽流。
    """

    if plume_prob < CERTAIN_BG_PROB_THR:
        return "certain_bg", "plume_prob_below_certain_bg_threshold"

    if plume_prob < UNCERTAIN_PROB_THR:
        return "uncertain_bg", "plume_prob_below_uncertain_threshold"

    if plume_prob < CONFIDENT_PROB_THR:
        return "possible_plume", "plume_prob_possible"

    return "confident_plume", "plume_prob_confident"




def build_physics_score(physics_cam, coverage_map, ranking_map, low_cam, valid_mask):
    physics_cam = normalize_valid_area(physics_cam, valid_mask, 1, 99)
    coverage_map = normalize_valid_area(coverage_map.astype(np.float32), valid_mask, 1, 99)
    ranking_map = normalize_valid_area(ranking_map, valid_mask, 1, 99)
    low_cam = normalize_valid_area(low_cam, valid_mask, 1, 99)

    score = (
        PHYSICS_CAM_WEIGHT * physics_cam
        + PHYSICS_COVERAGE_WEIGHT * coverage_map
        + PHYSICS_RANKING_WEIGHT * ranking_map
        + PHYSICS_LOW_WEIGHT * low_cam
    )

    score[~valid_mask] = 0.0
    score = normalize_valid_area(score, valid_mask, 1, 99)
    return score.astype(np.float32)


def build_negative_masks(negative_cam, valid_mask):
    """
    v5.2 negative filter:
    - USE_NEGATIVE_FILTER=False 时不执行任何 negative 过滤；
    - strong 只用 neg_hard 过滤；
    - weak / low 用 neg_soft 过滤；
    - 阈值整体放松，避免真实羽流被 negative CAM 删除。
    """
    if not USE_NEGATIVE_FILTER:
        empty = np.zeros_like(valid_mask, dtype=bool)
        return empty, empty, empty

    negative_cam = normalize_valid_area(negative_cam, valid_mask, 1, 99)
    neg_hard = (negative_cam >= NEGATIVE_HARD_THR) & valid_mask
    neg_soft = (negative_cam >= NEGATIVE_SOFT_THR) & valid_mask
    neg_ignore = (negative_cam >= NEGATIVE_IGNORE_THR) & valid_mask
    return neg_hard, neg_soft, neg_ignore




def build_uncertain_ignore_mask(score, anomaly_low, valid_mask, nodata_boundary, negative_ignore):
    values = anomaly_low[valid_mask]

    if values.size == 0:
        anomaly_thr = 1.0
    else:
        anomaly_thr = float(np.percentile(values, UNCERTAIN_IGNORE_ANOMALY_PERCENTILE))

    uncertain = (
        (score >= UNCERTAIN_IGNORE_SCORE_THR)
        & (anomaly_low >= anomaly_thr)
        & valid_mask
        & (~nodata_boundary)
        & (~negative_ignore)
    ).astype(np.uint8)

    uncertain = filter_components(uncertain, min_area=MIN_LOW_AREA, max_area_ratio=UNCERTAIN_IGNORE_MAX_AREA_RATIO)
    uncertain_score = score * anomaly_low

    uncertain = cap_mask_area(
        uncertain,
        score_map=uncertain_score,
        max_area_ratio=UNCERTAIN_IGNORE_MAX_AREA_RATIO,
    )

    return uncertain.astype(np.uint8), anomaly_thr


def select_low_density_components(low_candidate, low_score, gate):
    low_candidate = low_candidate.astype(np.uint8)

    if low_candidate.sum() == 0:
        return np.zeros_like(low_candidate, dtype=np.uint8), {
            "raw_low_component_count": 0,
            "kept_low_component_count": 0,
            "low_area_limit": 0,
        }

    h, w = low_candidate.shape

    if gate == "possible_plume":
        max_components = POSSIBLE_LOW_MAX_COMPONENTS
        max_area_ratio = POSSIBLE_LOW_MAX_AREA_RATIO
    else:
        max_components = CONFIDENT_LOW_MAX_COMPONENTS
        max_area_ratio = CONFIDENT_LOW_MAX_AREA_RATIO

    max_total_area = int(h * w * max_area_ratio)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(low_candidate, connectivity=8)
    components = []

    for i in range(1, num_labels):
        x, y, bw, bh, area = stats[i]
        area = int(area)

        if area < MIN_LOW_AREA:
            continue

        comp = labels == i
        comp_scores = low_score[comp]

        mean_score = float(comp_scores.mean())
        max_score = float(comp_scores.max())

        if mean_score < LOW_COMPONENT_MIN_MEAN_SCORE:
            continue

        if max_score < LOW_COMPONENT_MIN_PEAK_SCORE:
            continue

        bbox_area = max(1, int(bw * bh))
        extent = area / bbox_area

        if area > LOW_COMPONENT_LARGE_AREA and extent > LOW_COMPONENT_MAX_EXTENT_FOR_LARGE:
            continue

        quality = (
            0.55 * mean_score
            + 0.30 * max_score
            + 0.15 * min(1.0, np.log1p(area) / np.log1p(300))
        )

        components.append({"label": i, "area": area, "quality": quality})

    components.sort(key=lambda x: x["quality"], reverse=True)

    out = np.zeros_like(low_candidate, dtype=np.uint8)
    used_area = 0
    kept = 0

    for comp_info in components:
        if kept >= max_components:
            break

        area = comp_info["area"]

        if used_area + area > max_total_area:
            if kept > 0:
                continue

            comp_mask = (labels == comp_info["label"]).astype(np.uint8)
            partial = cap_mask_area(
                comp_mask,
                score_map=low_score,
                max_area_ratio=max_total_area / max(1, h * w),
            )
            out[partial > 0] = 1
            used_area += int(partial.sum())
            kept += 1
            break

        out[labels == comp_info["label"]] = 1
        used_area += area
        kept += 1

    debug = {
        "raw_low_component_count": len(components),
        "kept_low_component_count": kept,
        "low_area_limit": max_total_area,
    }

    return out.astype(np.uint8), debug


def generate_foreground_branches_v5(
    physics_score,
    low_cam,
    coverage_map,
    ranking_map,
    anomaly,
    anomaly_low,
    negative_cam,
    valid_mask,
    nodata_boundary,
    gate,
    plume_prob,
    prompt_conf,
):
    anomaly_values = anomaly[valid_mask]

    if anomaly_values.size == 0:
        anomaly_thr = 1.0
    else:
        anomaly_thr = float(np.percentile(anomaly_values, ANOMALY_PERCENTILE))

    if gate == "possible_plume":
        low_anomaly_percentile = LOW_ANOMALY_PERCENTILE_POSSIBLE
        low_score_thr = LOW_SCORE_THR_POSSIBLE
    else:
        low_anomaly_percentile = LOW_ANOMALY_PERCENTILE_CONFIDENT
        low_score_thr = LOW_SCORE_THR_CONFIDENT

        if plume_prob > 0.90 and prompt_conf > PROMPT_CONF_HIGH_THR:
            low_score_thr -= 0.03
            low_anomaly_percentile -= 4

        if plume_prob > 0.98 and prompt_conf > PROMPT_CONF_HIGH_THR:
            low_score_thr -= 0.02
            low_anomaly_percentile -= 4

        low_score_thr = max(0.20, low_score_thr)
        low_anomaly_percentile = max(60, low_anomaly_percentile)

    low_values = anomaly_low[valid_mask]
    if low_values.size == 0:
        low_anomaly_thr = 1.0
    else:
        low_anomaly_thr = float(np.percentile(low_values, low_anomaly_percentile))

    neg_hard, neg_soft, neg_ignore = build_negative_masks(negative_cam, valid_mask)

    strong_support = (
        (physics_score >= STRONG_SCORE_THR)
        & (ranking_map >= MIN_RANKING_FOR_STRONG)
        & valid_mask
        & (~nodata_boundary)
        & (~neg_hard)
    )

    if MIN_COVERAGE_OR_ANOMALY_FOR_STRONG:
        strong_support = strong_support & ((coverage_map > 0) | (anomaly >= anomaly_thr))

    strong = filter_components(
        strong_support.astype(np.uint8),
        min_area=MIN_CORE_AREA,
        max_area_ratio=MAX_COMPONENT_AREA_RATIO,
    )

    weak_negative_ok = (~neg_soft) | (
        USE_NEGATIVE_SOFT_OVERRIDE
        & (physics_score >= NEGATIVE_OVERRIDE_PHYSICS_THR)
        & (ranking_map >= NEGATIVE_OVERRIDE_RANKING_THR)
        & ((coverage_map > 0) | (anomaly_low >= low_anomaly_thr))
    )

    weak_candidate = (
        (physics_score >= WEAK_SCORE_THR)
        & (ranking_map >= MIN_RANKING_FOR_WEAK)
        & valid_mask
        & (~nodata_boundary)
        & weak_negative_ok
        & (~neg_hard)
    ).astype(np.uint8)

    weak_candidate[(strong > 0)] = 1

    weak_grow_raw = keep_weak_near_core(
        weak_mask=weak_candidate,
        core_mask=strong,
        min_area=MIN_WEAK_AREA,
        dilate_iter=WEAK_CONNECT_DILATE_ITER,
    )

    weak_grow = limit_grow_area_by_gate(
        strong=strong,
        weak=weak_grow_raw,
        score_map=physics_score,
        gate=gate,
    )

    low_score = normalize_valid_area(
        LOW_CAM_SCORE_WEIGHT * low_cam
        + LOW_RANKING_SCORE_WEIGHT * ranking_map
        + LOW_ANOMALY_SCORE_WEIGHT * anomaly_low,
        valid_mask,
        1,
        99,
    )

    low_negative_ok = (~neg_soft) | (
        USE_NEGATIVE_SOFT_OVERRIDE
        & (physics_score >= NEGATIVE_OVERRIDE_PHYSICS_THR)
        & (ranking_map >= NEGATIVE_OVERRIDE_RANKING_THR)
        & (anomaly_low >= low_anomaly_thr)
    )

    low_candidate = (
        (low_score >= low_score_thr)
        & (ranking_map >= MIN_RANKING_FOR_LOW)
        & (anomaly_low >= low_anomaly_thr)
        & valid_mask
        & (~nodata_boundary)
        & low_negative_ok
        & (~neg_hard)
    )

    if MIN_COVERAGE_OR_ANOMALY_FOR_LOW:
        low_candidate = low_candidate & ((coverage_map > 0) | (anomaly_low >= low_anomaly_thr))

    low_candidate = low_candidate.astype(np.uint8)
    low_candidate[(strong > 0) | (weak_grow > 0)] = 0

    low_seed, low_component_debug = select_low_density_components(
        low_candidate=low_candidate,
        low_score=low_score,
        gate=gate,
    )

    stats = {
        "anomaly_thr": anomaly_thr,
        "low_anomaly_thr": low_anomaly_thr,
        "low_anomaly_percentile": low_anomaly_percentile,
        "low_score_thr": low_score_thr,
        "raw_strong_area": int(strong.sum()),
        "raw_weak_grow_area": int(weak_grow_raw.sum()),
        "weak_grow_limited_area": int(weak_grow.sum()),
        "raw_low_seed_area": int(low_candidate.sum()),
        "low_seed_limited_area": int(low_seed.sum()),
        "raw_low_component_count": low_component_debug["raw_low_component_count"],
        "kept_low_component_count": low_component_debug["kept_low_component_count"],
        "low_area_limit": low_component_debug["low_area_limit"],
        "negative_hard_area": int(neg_hard.sum()),
        "negative_soft_area": int(neg_soft.sum()),
        "negative_ignore_area": int(neg_ignore.sum()),
    }

    return strong, weak_grow, low_seed, low_score, neg_ignore, stats


def generate_mask_from_cam(data, is_known_positive=False):
    physics_cam = safe_get(data, CAM_KEY_PHYSICS, None)
    if physics_cam is None:
        physics_cam = safe_get(data, "enh_refined_highres", safe_get(data, "attn_highres"))

    if physics_cam is None:
        raise KeyError("No valid CAM found. Need physics_refined_highres or enh_refined_highres or attn_highres.")

    dynamic_cam = safe_get(data, CAM_KEY_DYNAMIC, physics_cam)
    suppressed_cam = safe_get(data, CAM_KEY_SUPPRESSED, physics_cam)
    low_cam = safe_get(data, CAM_KEY_LOW, dynamic_cam)
    negative_cam = safe_get(data, CAM_KEY_NEGATIVE, np.zeros_like(physics_cam))

    coverage_map = safe_get(data, CAM_KEY_COVERAGE, np.zeros_like(physics_cam))
    ranking_map = safe_get(data, CAM_KEY_RANKING, safe_get(data, "enh_norm", np.zeros_like(physics_cam)))
    anomaly = safe_get(data, CAM_KEY_ANOMALY, np.zeros_like(physics_cam))
    anomaly_low = safe_get(data, CAM_KEY_ANOMALY_LOW, anomaly)
    valid_mask = safe_get(data, CAM_KEY_VALID, np.ones_like(physics_cam).astype(bool))

    plume_prob = float(data.get("plume_prob", 1.0))
    prompt_conf, prompt_margin = get_prompt_confidence(data)

    physics_cam = sanitize_float_map(physics_cam, "physics_cam")
    dynamic_cam = sanitize_float_map(dynamic_cam, "dynamic_cam")
    suppressed_cam = sanitize_float_map(suppressed_cam, "suppressed_cam")
    low_cam = sanitize_float_map(low_cam, "low_cam")
    negative_cam = sanitize_float_map(negative_cam, "negative_cam")
    coverage_map = sanitize_float_map(coverage_map, "coverage_map")
    ranking_map = sanitize_float_map(ranking_map, "ranking_map")
    anomaly = sanitize_float_map(anomaly, "anomaly")
    anomaly_low = sanitize_float_map(anomaly_low, "anomaly_low")
    valid_mask = np.asarray(valid_mask).astype(bool)

    h, w = physics_cam.shape
    target_shape = (h, w)

    dynamic_cam = resize_like(dynamic_cam, target_shape)
    suppressed_cam = resize_like(suppressed_cam, target_shape)
    low_cam = resize_like(low_cam, target_shape)
    negative_cam = resize_like(negative_cam, target_shape)
    coverage_map = resize_like(coverage_map, target_shape)
    ranking_map = resize_like(ranking_map, target_shape)
    anomaly = resize_like(anomaly, target_shape)
    anomaly_low = resize_like(anomaly_low, target_shape)
    valid_mask = resize_like(valid_mask.astype(np.uint8), target_shape, cv2.INTER_NEAREST).astype(bool)

    # v5.2: 有效像素数量，用于 core_ratio / negative_ratio 等 debug 统计。
    valid_pixels = max(int(valid_mask.sum()), 1)

    physics_cam = normalize_valid_area(physics_cam, valid_mask, 1, 99)
    dynamic_cam = normalize_valid_area(dynamic_cam, valid_mask, 1, 99)
    suppressed_cam = normalize_valid_area(suppressed_cam, valid_mask, 1, 99)
    low_cam = normalize_valid_area(low_cam, valid_mask, 1, 99)
    negative_cam = normalize_valid_area(negative_cam, valid_mask, 1, 99)
    # v5.2: soft coverage 用于 physics_score，binary coverage 用于逻辑约束。
    coverage_map = normalize_valid_area(coverage_map, valid_mask, 1, 99)
    coverage_binary = (coverage_map > 0.5).astype(np.float32)
    ranking_map = normalize_valid_area(ranking_map, valid_mask, 1, 99)
    anomaly = normalize_valid_area(anomaly, valid_mask, 1, 99)
    anomaly_low = normalize_valid_area(anomaly_low, valid_mask, 1, 99)

    if USE_PHYSICS_SCORE:
        physics_score = build_physics_score(
            physics_cam=suppressed_cam,
            coverage_map=coverage_map,
            ranking_map=ranking_map,
            low_cam=low_cam,
            valid_mask=valid_mask,
        )
    else:
        physics_score = suppressed_cam

    nodata_boundary = np.zeros_like(valid_mask, dtype=bool)
    if USE_NODATA_BOUNDARY_SUPPRESSION:
        nodata_boundary = build_nodata_boundary(valid_mask, width=NODATA_BOUNDARY_WIDTH)

    negative_hard, negative_soft, negative_ignore = build_negative_masks(negative_cam, valid_mask)

    gate, gate_reason = decide_gate_v5(plume_prob, prompt_conf)

    strong = np.zeros((h, w), dtype=np.uint8)
    weak_grow = np.zeros((h, w), dtype=np.uint8)
    low_seed = np.zeros((h, w), dtype=np.uint8)

    anomaly_thr = -1.0
    low_anomaly_thr = -1.0
    low_anomaly_percentile = -1
    low_score_thr = -1.0
    raw_strong_area = 0
    raw_weak_grow_area = 0
    weak_grow_limited_area = 0
    raw_low_seed_area = 0
    low_seed_limited_area = 0
    raw_low_component_count = 0
    kept_low_component_count = 0
    low_area_limit = 0

    promote_candidate_area = 0
    promoted_strong_area = 0

    ignore_recovery_candidate_area = 0
    ignore_recovered_area = 0
    empty_before_fallback = 0
    positive_fallback_used = 0
    fallback_candidate_area = 0
    fallback_selected_area = 0
    fallback_score_threshold = -1.0

    negative_hard_area = int(negative_hard.sum())
    negative_soft_area = int(negative_soft.sum())
    negative_ignore_area = int(negative_ignore.sum())

    gated_negative = False
    allow_foreground = False

    ignore_score = np.maximum(physics_score * anomaly_low, low_cam * ranking_map)

    if gate == "certain_bg":
        mask = np.zeros((h, w), dtype=np.uint8)
        mask[~valid_mask] = IGNORE_INDEX
        gated_negative = True
        allow_foreground = False

    elif gate == "uncertain_bg":
        mask = np.zeros((h, w), dtype=np.uint8)

        uncertain_ignore, low_anomaly_thr = build_uncertain_ignore_mask(
            score=physics_score,
            anomaly_low=anomaly_low,
            valid_mask=valid_mask,
            nodata_boundary=nodata_boundary,
            negative_ignore=negative_ignore,
        )

        mask[uncertain_ignore > 0] = IGNORE_INDEX
        mask[negative_ignore] = IGNORE_INDEX
        mask[~valid_mask] = IGNORE_INDEX

        mask = cap_ignore_area(
            mask=mask,
            score_map=ignore_score,
            valid_mask=valid_mask,
            max_ignore_ratio=MAX_IGNORE_AREA_RATIO,
        )

        gated_negative = True
        allow_foreground = False

    else:
        allow_foreground = True

        strong, weak_grow, low_seed, low_score, neg_ignore, branch_stats = generate_foreground_branches_v5(
            physics_score=physics_score,
            low_cam=low_cam,
            coverage_map=coverage_binary,
            ranking_map=ranking_map,
            anomaly=anomaly,
            anomaly_low=anomaly_low,
            negative_cam=negative_cam,
            valid_mask=valid_mask,
            nodata_boundary=nodata_boundary,
            gate=gate,
            plume_prob=plume_prob,
            prompt_conf=prompt_conf,
        )

        anomaly_thr = branch_stats["anomaly_thr"]
        low_anomaly_thr = branch_stats["low_anomaly_thr"]
        low_anomaly_percentile = branch_stats["low_anomaly_percentile"]
        low_score_thr = branch_stats["low_score_thr"]
        raw_strong_area = branch_stats["raw_strong_area"]
        raw_weak_grow_area = branch_stats["raw_weak_grow_area"]
        weak_grow_limited_area = branch_stats["weak_grow_limited_area"]
        raw_low_seed_area = branch_stats["raw_low_seed_area"]
        low_seed_limited_area = branch_stats["low_seed_limited_area"]
        raw_low_component_count = branch_stats["raw_low_component_count"]
        kept_low_component_count = branch_stats["kept_low_component_count"]
        low_area_limit = branch_stats["low_area_limit"]
        negative_hard_area = branch_stats["negative_hard_area"]
        negative_soft_area = branch_stats["negative_soft_area"]
        negative_ignore_area = branch_stats["negative_ignore_area"]

        # final = np.zeros((h, w), dtype=np.uint8)
        # final[strong > 0] = 1
        # final[(weak_grow > 0) | (low_seed > 0)] = 2
        #
        # final[negative_hard] = 0
        #
        # mask = final.copy()
        # mask[~valid_mask] = IGNORE_INDEX
        final = np.zeros((h, w), dtype=np.uint8)
        final[strong > 0] = 1
        final[(weak_grow > 0) | (low_seed > 0)] = 2

        final[negative_hard] = 0

        mask = final.copy()
        mask[~valid_mask] = IGNORE_INDEX

        # =========================
        # v5.4: Weak-to-Strong Promotion
        # 只把已有 weak/low 的可靠部分提升为 strong，不新增前景
        # =========================
        mask, promote_candidate_area, promoted_strong_area = promote_weak_to_strong(
            mask=mask,
            physics_score=physics_score,
            ranking_map=ranking_map,
            coverage_map=coverage_binary,
            anomaly=anomaly,
            valid_mask=valid_mask,
            negative_hard=negative_hard,
        )

        mask[(negative_ignore) & (final == 0)] = IGNORE_INDEX

        if USE_IGNORE_BAND:
            fg = (final > 0).astype(np.uint8)
            if fg.sum() > 0:
                kernel = np.ones((3, 3), dtype=np.uint8)
                dilated = cv2.dilate(fg, kernel, iterations=IGNORE_DILATE_ITER).astype(bool)
                band = dilated & (final == 0) & valid_mask & (~negative_hard)
                mask[band] = IGNORE_INDEX

        if USE_IGNORE_FOR_UNCERTAIN and (final > 0).sum() == 0:
            anomaly_values = anomaly_low[valid_mask]
            if anomaly_values.size > 0:
                weak_anomaly_thr = float(np.percentile(anomaly_values, 85))
            else:
                weak_anomaly_thr = 1.0

            uncertain = (
                (physics_score >= WEAK_SCORE_THR * 0.8)
                & (anomaly_low >= weak_anomaly_thr)
                & (ranking_map >= MIN_RANKING_FOR_LOW)
                & valid_mask
                & (~nodata_boundary)
                & (~negative_hard)
            )
            mask[uncertain] = IGNORE_INDEX

        # V16 optimized v2：只恢复与已有前景相邻且物理证据充分的 Ignore。
        mask, ignore_recovery_candidate_area, ignore_recovered_area = recover_ignore_to_weak(
            mask=mask,
            physics_score=physics_score,
            low_score=low_score,
            ranking_map=ranking_map,
            anomaly_low=anomaly_low,
            valid_mask=valid_mask,
            nodata_boundary=nodata_boundary,
            negative_soft=negative_soft,
            negative_hard=negative_hard,
        )

        # v5.2: 不再用 prompt_confidence 抑制 weak / low 区域。
        # prompt_conf 只作为 debug 字段保留。
        mask = cap_ignore_area(
            mask=mask,
            score_map=ignore_score,
            valid_mask=valid_mask,
            max_ignore_ratio=MAX_IGNORE_AREA_RATIO,
        )

    # V16 optimized v2：已知正样本为空时，用严格约束的小面积 weak 回退。
    empty_before_fallback = int(
        is_known_positive and (((mask == 1) | (mask == 2)).sum() == 0)
    )
    if empty_before_fallback:
        fallback_mask, fallback_candidate_area, fallback_selected_area, fallback_score_threshold = (
            build_positive_empty_fallback(
                physics_score=physics_score,
                low_score=low_cam,
                ranking_map=ranking_map,
                anomaly_low=anomaly_low,
                coverage_map=coverage_binary,
                valid_mask=valid_mask,
                nodata_boundary=nodata_boundary,
                negative_hard=negative_hard,
            )
        )
        if fallback_selected_area > 0:
            mask[fallback_mask > 0] = 2
            mask[~valid_mask] = IGNORE_INDEX
            positive_fallback_used = 1
            gated_negative = False
            allow_foreground = True

    final_fg_area = int(((mask == 1) | (mask == 2)).sum())
    core_ratio = float(strong.sum()) / valid_pixels
    final_area_from_components = int(strong.sum() + weak_grow.sum() + low_seed.sum())

    debug = {
        "plume_prob": plume_prob,
        "prompt_conf": prompt_conf,
        "prompt_margin": prompt_margin,
        "gate": gate,
        "gate_reason": gate_reason,
        "gated_negative": int(gated_negative),
        "allow_foreground": int(allow_foreground),
        "anomaly_thr": anomaly_thr,
        "low_anomaly_thr": low_anomaly_thr,
        "low_anomaly_percentile": low_anomaly_percentile,
        "low_score_thr": low_score_thr,
        "core_ratio": core_ratio,
        "raw_strong_area": raw_strong_area,
        "raw_weak_grow_area": raw_weak_grow_area,
        "weak_grow_limited_area": weak_grow_limited_area,
        "raw_low_seed_area": raw_low_seed_area,
        "low_seed_limited_area": low_seed_limited_area,
        "raw_low_component_count": raw_low_component_count,
        "kept_low_component_count": kept_low_component_count,
        "low_area_limit": low_area_limit,
        "negative_hard_area": negative_hard_area,
        "negative_soft_area": negative_soft_area,
        "negative_ignore_area": negative_ignore_area,
        "strong_area": int(strong.sum()),
        "weak_grow_area": int(weak_grow.sum()),
        "low_seed_area": int(low_seed.sum()),
        "final_fg_area": final_fg_area,
        "final_area_ratio": float(final_fg_area) / max(mask.size, 1),
        "ignore_area": int((mask == IGNORE_INDEX).sum()),
        "ignore_area_ratio": float((mask == IGNORE_INDEX).sum()) / max(mask.size, 1),
        "final_area_from_components": final_area_from_components,
        "physics_score_max": float(physics_score[valid_mask].max()) if valid_mask.any() else 0.0,
        "physics_score_mean": float(physics_score[valid_mask].mean()) if valid_mask.any() else 0.0,
        "coverage_area": int((coverage_binary > 0).sum()) if "coverage_binary" in locals() else 0,
        "ranking_mean": float(ranking_map[valid_mask].mean()) if valid_mask.any() else 0.0,
        "negative_hard_ratio": float(negative_hard.sum()) / valid_pixels,
        "negative_soft_ratio": float(negative_soft.sum()) / valid_pixels,
        "valid_pixels": valid_pixels,

        "promote_candidate_area": promote_candidate_area,
        "promoted_strong_area": promoted_strong_area,

        "ignore_recovery_candidate_area": ignore_recovery_candidate_area,
        "ignore_recovered_area": ignore_recovered_area,
        "empty_before_fallback": empty_before_fallback,
        "positive_fallback_used": positive_fallback_used,
        "fallback_candidate_area": fallback_candidate_area,
        "fallback_selected_area": fallback_selected_area,
        "fallback_score_threshold": fallback_score_threshold,
    }

    return mask.astype(np.uint8), strong, weak_grow, low_seed, physics_score, debug


# =====================================================
# 9. Main
# =====================================================

def build_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Generate V16 optimized-v2 pseudo masks with the original rules, "
            "but with all paths supplied from command line."
        )
    )
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--cam-dir", required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--split-file", default="")
    parser.add_argument("--image-dir", default="")
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--positive-class", default=POSITIVE_CLASS)
    parser.add_argument("--force-known-negative-empty", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--strict-xml-label", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--save-binary-mask", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--ablation",
        default="full_v16",
        choices=[
            "full_v16",
            "wo_physics",
            "wo_negative",
            "no_ignore",
            "strong_only",
            "no_area_limit",
            "no_component_filter",
        ],
        help="Optional single-factor ablation. full_v16 preserves original optimized-v2 behavior.",
    )
    return parser


def configure_from_args(args):
    global DATA_ROOT, SPLIT_NAME, SPLIT_FILE, ROOT_DIR, CAM_ROOT, CAM_DIR
    global IMAGE_DIR, SAVE_ROOT, SAVE_MASK_DIR, SAVE_BINARY_MASK_DIR, SAVE_DEBUG_DIR, SAVE_VIS_DIR
    global POSITIVE_CLASS, FORCE_KNOWN_NEGATIVE_EMPTY, STRICT_XML_LABEL, SAVE_BINARY_MASK
    global USE_PHYSICS_SCORE, USE_NEGATIVE_FILTER, USE_IGNORE_BAND, USE_IGNORE_FOR_UNCERTAIN
    global MAX_IGNORE_AREA_RATIO, MIN_CORE_AREA, MIN_WEAK_AREA, MIN_LOW_AREA, MAX_COMPONENT_AREA_RATIO
    global POSSIBLE_MAX_GROW_TO_CORE_RATIO, CONFIDENT_MAX_GROW_TO_CORE_RATIO
    global POSSIBLE_LOW_MAX_AREA_RATIO, CONFIDENT_LOW_MAX_AREA_RATIO
    global POSSIBLE_LOW_MAX_COMPONENTS, CONFIDENT_LOW_MAX_COMPONENTS

    DATA_ROOT = args.data_root
    SPLIT_NAME = args.split
    SPLIT_FILE = args.split_file or f"{DATA_ROOT}/ImageSets/Main/{SPLIT_NAME}.txt"
    CAM_DIR = args.cam_dir
    CAM_ROOT = str(Path(CAM_DIR).parent)
    ROOT_DIR = str(Path(args.output_root).parent)
    IMAGE_DIR = args.image_dir or f"{DATA_ROOT}/JPEGImages"
    SAVE_ROOT = args.output_root
    SAVE_MASK_DIR = f"{SAVE_ROOT}/masks_multilevel"
    SAVE_BINARY_MASK_DIR = f"{SAVE_ROOT}/masks_binary"
    SAVE_DEBUG_DIR = f"{SAVE_ROOT}/debug"
    SAVE_VIS_DIR = f"{SAVE_ROOT}/vis"
    POSITIVE_CLASS = args.positive_class
    FORCE_KNOWN_NEGATIVE_EMPTY = args.force_known_negative_empty
    STRICT_XML_LABEL = args.strict_xml_label
    SAVE_BINARY_MASK = args.save_binary_mask

    if args.ablation == "wo_physics":
        USE_PHYSICS_SCORE = False
    elif args.ablation == "wo_negative":
        USE_NEGATIVE_FILTER = False
    elif args.ablation == "no_ignore":
        USE_IGNORE_BAND = False
        USE_IGNORE_FOR_UNCERTAIN = False
        MAX_IGNORE_AREA_RATIO = 0.0
    elif args.ablation == "no_area_limit":
        MAX_COMPONENT_AREA_RATIO = 1.0
        POSSIBLE_MAX_GROW_TO_CORE_RATIO = 999.0
        CONFIDENT_MAX_GROW_TO_CORE_RATIO = 999.0
        POSSIBLE_LOW_MAX_AREA_RATIO = 1.0
        CONFIDENT_LOW_MAX_AREA_RATIO = 1.0
        POSSIBLE_LOW_MAX_COMPONENTS = 999999
        CONFIDENT_LOW_MAX_COMPONENTS = 999999
        MAX_IGNORE_AREA_RATIO = 1.0
    elif args.ablation == "no_component_filter":
        MIN_CORE_AREA = 1
        MIN_WEAK_AREA = 1
        MIN_LOW_AREA = 1

    for p in [SAVE_MASK_DIR, SAVE_BINARY_MASK_DIR, SAVE_DEBUG_DIR, SAVE_VIS_DIR]:
        os.makedirs(p, exist_ok=True)


def apply_output_ablation(mask, ablation):
    if ablation == "strong_only":
        mask = mask.copy()
        mask[mask == 2] = 0
    return mask


def main():
    args = build_parser().parse_args()
    configure_from_args(args)

    print("=" * 80)
    print("V16 optimized-v2 CAM-to-mask CLI")
    print(json.dumps({
        "ablation": args.ablation,
        "data_root": DATA_ROOT,
        "split_name": SPLIT_NAME,
        "split_file": SPLIT_FILE,
        "cam_dir": CAM_DIR,
        "image_dir": IMAGE_DIR,
        "save_root": SAVE_ROOT,
        "path_source": "argparse CLI; no hardcoded experiment directory",
    }, indent=2))
    print("=" * 80)

    image_ids = load_split(SPLIT_FILE)
    debug_csv_path = Path(SAVE_DEBUG_DIR) / "mask_debug.csv"

    fieldnames = [
        "image_id",
        "image_level_label",
        "known_negative_forced_empty",
        "plume_prob",
        "prompt_conf",
        "prompt_margin",
        "gate",
        "gate_reason",
        "gated_negative",
        "allow_foreground",
        "anomaly_thr",
        "low_anomaly_thr",
        "low_anomaly_percentile",
        "low_score_thr",
        "core_ratio",
        "raw_strong_area",
        "raw_weak_grow_area",
        "weak_grow_limited_area",
        "raw_low_seed_area",
        "low_seed_limited_area",
        "raw_low_component_count",
        "kept_low_component_count",
        "low_area_limit",
        "negative_hard_area",
        "negative_soft_area",
        "negative_ignore_area",
        "strong_area",
        "weak_grow_area",
        "low_seed_area",

        "promote_candidate_area",
        "promoted_strong_area",

        "ignore_recovery_candidate_area",
        "ignore_recovered_area",
        "empty_before_fallback",
        "positive_fallback_used",
        "fallback_candidate_area",
        "fallback_selected_area",
        "fallback_score_threshold",

        "final_fg_area",
        "final_area_ratio",
        "ignore_area",
        "ignore_area_ratio",
        "final_area_from_components",
        "physics_score_max",
        "physics_score_mean",
        "coverage_area",
        "ranking_mean",
        "negative_hard_ratio",
        "negative_soft_ratio",
        "valid_pixels",
    ]

    with open(debug_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        missing_cam = 0
        positive_count = 0
        negative_count = 0
        forced_negative_count = 0

        for image_id in tqdm(image_ids, desc="CAM to pseudo mask gate v5 physics V16"):
            cam_path = Path(CAM_DIR) / f"{image_id}.npy"
            if not cam_path.exists():
                missing_cam += 1
                continue

            loaded = np.load(cam_path, allow_pickle=True)
            try:
                data = loaded.item()
            except ValueError as exc:
                raise ValueError(f"CAM file must contain a saved dict: {cam_path}") from exc
            if not isinstance(data, dict):
                raise TypeError(f"CAM file content must be dict, got {type(data)!r}: {cam_path}")

            image_level_label = get_image_level_label(
                DATA_ROOT, image_id, POSITIVE_CLASS
            )
            if image_level_label == 1:
                positive_count += 1
            elif image_level_label == 0:
                negative_count += 1

            force_empty = bool(
                FORCE_KNOWN_NEGATIVE_EMPTY and image_level_label == 0
            )
            forced_negative_count += int(force_empty)

            if force_empty:
                mask, strong, weak_grow, low_seed, physics_score, debug = (
                    build_known_negative_result(data)
                )
            else:
                mask, strong, weak_grow, low_seed, physics_score, debug = (
                    generate_mask_from_cam(
                        data, is_known_positive=(image_level_label == 1)
                    )
                )

            mask = apply_output_ablation(mask, args.ablation)

            save_mask(mask, Path(SAVE_MASK_DIR) / f"{image_id}.png")
            if SAVE_BINARY_MASK:
                save_binary_mask(
                    mask, Path(SAVE_BINARY_MASK_DIR) / f"{image_id}.png"
                )

            cv2.imwrite(
                str(Path(SAVE_DEBUG_DIR) / f"{image_id}_strong.png"),
                strong.astype(np.uint8) * 255,
            )
            cv2.imwrite(
                str(Path(SAVE_DEBUG_DIR) / f"{image_id}_weak_grow.png"),
                weak_grow.astype(np.uint8) * 255,
            )
            cv2.imwrite(
                str(Path(SAVE_DEBUG_DIR) / f"{image_id}_low_seed.png"),
                low_seed.astype(np.uint8) * 255,
            )
            cv2.imwrite(
                str(Path(SAVE_DEBUG_DIR) / f"{image_id}_physics_score.png"),
                np.uint8(np.clip(physics_score, 0.0, 1.0) * 255),
            )

            image_path = find_file(IMAGE_DIR, image_id, IMAGE_EXTS)
            if image_path is not None:
                overlay_mask(
                    image_path, mask, Path(SAVE_VIS_DIR) / f"{image_id}.png"
                )

            row = {
                "image_id": image_id,
                "image_level_label": image_level_label,
                "known_negative_forced_empty": int(force_empty),
            }
            row.update(debug)
            writer.writerow(row)

    print("=" * 80)
    print("CAM to pseudo mask gate v5.2 physics V16 optimized v2 finished")
    print(f"SPLIT_NAME: {SPLIT_NAME}")
    print(f"CAM_DIR: {CAM_DIR}")
    print(f"SAVE_ROOT: {SAVE_ROOT}")
    print(f"Missing CAM: {missing_cam}")
    print(f"Positive images: {positive_count}")
    print(f"Negative images: {negative_count}")
    print(f"Forced empty negatives: {forced_negative_count}")
    print(f"Multi-level masks: {SAVE_MASK_DIR}")
    if SAVE_BINARY_MASK:
        print(f"Binary masks: {SAVE_BINARY_MASK_DIR}")
    print("=" * 80)


if __name__ == "__main__":
    main()
