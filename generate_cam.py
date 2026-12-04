# -*- coding: utf-8 -*-
"""
generate_cam_task_adapted_v2.py

用于 CLIP-ES + LoRA + ENH 物理约束训练后的 CAM 生成脚本。

主要优化：
1. Dynamic Prompt CAM Fusion：每个 positive prompt 单独生成 CAM，根据图文相似度 Top-K 加权融合；
2. Negative CAM Suppression：生成 background/negative prompt CAM，用于抑制背景误激活；
3. Physics-guided CAM Refinement：融合 CAM、coverage_map、ranking_map、anomaly，与训练阶段 ENH Coverage / Ranking Loss 对齐；
4. 保存 prompt 权重、negative CAM、coverage/ranking map 等中间结果，便于后续 cam_to_mask 和消融实验。
"""

import os
os.environ["MPLBACKEND"] = "Agg"

import argparse
from pathlib import Path
import json
import sys
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from torchvision.transforms import Compose, Normalize, Resize, ToTensor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import clip
from lora.inject import inject_lora
from lora.utils import load_lora_weights

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import scale_cam_image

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


# =====================================================
# 1. Config
# =====================================================

DATA_ROOT = ""

SPLIT_NAME = "test"
SPLIT_FILE = ""

# 建议与最新 physics v5 训练输出目录保持一致
ROOT_DIR = ""
# /media/rs/49a93377-182f-4131-a179-db7eba797954/LY/data/128/output/clip_lora_stable_v16/V16_B_pairwise_w0001/seed_42/checkpoints/best_local_joint_lora.pt
# LORA_PATH = f"{ROOT_DIR}/checkpoints/best_local_auprc_lora.pt"
# META_PATH = f"{ROOT_DIR}/checkpoints/best_local_auprc_lora.json"  # 若不存在，会自动回退到 config.json / 旧版 meta.pt
LORA_PATH = ""
META_PATH = ""

CAM_OUT_DIR = ""

IMAGE_ROOT = ""
NODATA_ROOT = ""
ENH_ROOT = ""

MODEL_NAME_FALLBACK = "ViT-B/16"
POSITIVE_CLASS = "methane plume"
BACKGROUND_CLASS = "background"

INPUT_SIZE = 128
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

PROCESS_ONLY_POSITIVE = False
SAVE_PNG = True

IMAGE_EXTS = [
    ".jpg", ".jpeg", ".png", ".tif", ".tiff",
    ".JPG", ".JPEG", ".PNG", ".TIF", ".TIFF",
]

# Dynamic Prompt
USE_DYNAMIC_PROMPT_FUSION = True
PROMPT_TOPK = 5
PROMPT_TEMPERATURE = 10.0
PROMPT_FUSION_MODE = "weighted"  # weighted / mean / max / mean_max

# Negative Prompt CAM
USE_NEGATIVE_CAM_SUPPRESSION = True
NEGATIVE_CAM_LAMBDA = 0.30
NEGATIVE_PROMPT_TOPK = 3

# ENH physics maps
LOCAL_ANOMALY_KERNEL = 31
LOW_DENSITY_ANOMALY_KERNEL = 61
COVERAGE_PERCENTILE = 90

# Physics fusion weights
PHYSICS_CAM_WEIGHT = 0.55
PHYSICS_COVERAGE_WEIGHT = 0.20
PHYSICS_RANKING_WEIGHT = 0.15
PHYSICS_ANOMALY_WEIGHT = 0.10

# Low-density branch weights
LOW_CAM_WEIGHT = 0.40
LOW_RANKING_WEIGHT = 0.25
LOW_ANOMALY_WEIGHT = 0.35

# Keep original anomaly refinements for comparison
ENH_ALPHA = 0.40
LOW_DENSITY_ALPHA = 0.55

NORMALIZE_CAM_BY_VALID = True


# =====================================================
# 2. Basic utils
# =====================================================

def load_split(split_file):
    image_ids = []
    with open(split_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                image_ids.append(Path(line.split()[0]).stem)
    return image_ids


def find_file(root, image_id, exts=IMAGE_EXTS):
    root = Path(root)
    image_id = Path(str(image_id)).stem

    for ext in exts:
        p = root / f"{image_id}{ext}"
        if p.exists():
            return p

    candidates = []
    for ext in exts:
        candidates.extend(list(root.glob(f"*{image_id}*{ext}")))

    if len(candidates) > 0:
        candidates = sorted(candidates, key=lambda x: len(x.name))
        return candidates[0]

    return None


def has_positive_label(data_root, image_id, positive_class):
    xml_path = Path(data_root) / "Annotations" / f"{image_id}.xml"
    if not xml_path.exists():
        return False

    tree = ET.parse(str(xml_path))
    root = tree.getroot()
    for obj in root.findall("object"):
        name = obj.findtext("name")
        if name is not None and name.strip().lower() == positive_class.lower():
            return True
    return False


def convert_image_to_rgb(image):
    return image.convert("RGB")


def build_clip_transform(image_size):
    return Compose(
        [
            Resize((image_size, image_size), interpolation=BICUBIC),
            convert_image_to_rgb,
            ToTensor(),
            Normalize(
                (0.48145466, 0.4578275, 0.40821073),
                (0.26862954, 0.26130258, 0.27577711),
            ),
        ]
    )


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
    out = np.clip(out, 0.0, 1.0)
    out[~valid_mask] = 0.0
    return out.astype(np.float32)


def read_valid_mask(image_id, width, height):
    nodata_path = find_file(NODATA_ROOT, image_id, IMAGE_EXTS)

    if nodata_path is None:
        return np.ones((height, width), dtype=bool)

    mask = Image.open(nodata_path).convert("L")
    mask = mask.resize((width, height), resample=Image.NEAREST)
    mask = np.array(mask)
    return mask > 0


def read_enh_array(image_id, width, height, valid_mask):
    enh_path = find_file(ENH_ROOT, image_id, IMAGE_EXTS)

    if enh_path is None:
        return None

    suffix = enh_path.suffix.lower()

    if suffix in [".tif", ".tiff"] and HAS_RASTERIO:
        with rasterio.open(enh_path) as src:
            enh = src.read(1).astype(np.float32)
            nodata = src.nodata

        valid = np.isfinite(enh)
        if nodata is not None:
            valid = valid & (enh != nodata)

        enh[~valid] = np.nan

    else:
        enh = np.array(Image.open(enh_path).convert("L")).astype(np.float32)

    if enh.shape != (height, width):
        enh = cv2.resize(enh, (width, height), interpolation=cv2.INTER_LINEAR)

    enh = enh.astype(np.float32)
    enh[~valid_mask] = np.nan
    return enh


def compute_local_anomaly(enh, valid_mask, kernel_size=31):
    valid_mask = valid_mask.astype(bool)

    if enh is None:
        return np.zeros(valid_mask.shape, dtype=np.float32)

    if kernel_size % 2 == 0:
        kernel_size += 1

    enh_norm = normalize_valid_area(enh, valid_mask, p_low=1, p_high=99)

    filled = enh_norm.copy()
    if valid_mask.any():
        filled[~valid_mask] = float(np.median(enh_norm[valid_mask]))
    else:
        filled[~valid_mask] = 0.0

    local_bg = cv2.medianBlur(np.uint8(filled * 255), kernel_size).astype(np.float32) / 255.0

    anomaly = filled - local_bg
    anomaly[anomaly < 0] = 0.0
    anomaly[~valid_mask] = 0.0

    anomaly = normalize_valid_area(anomaly, valid_mask, p_low=1, p_high=99)
    return anomaly.astype(np.float32)


def build_coverage_map(enh_norm, valid_mask, percentile=90):
    """ENH high-response map, aligned with ENH Coverage Loss."""
    valid_mask = valid_mask.astype(bool)
    coverage = np.zeros_like(enh_norm, dtype=np.float32)

    values = enh_norm[valid_mask & np.isfinite(enh_norm)]
    if values.size == 0:
        return coverage

    thr = np.percentile(values, percentile)
    coverage[(enh_norm >= thr) & valid_mask] = 1.0
    return coverage.astype(np.float32)


def build_ranking_map(enh, valid_mask):
    """Robust normalized raw ENH, aligned with ENH Ranking Loss."""
    return normalize_valid_area(enh, valid_mask, p_low=1, p_high=99)


def enh_soft_refine_cam(cam, anomaly, valid_mask, alpha=0.4):
    cam = cam.astype(np.float32)
    anomaly = anomaly.astype(np.float32)

    refined = cam * (1.0 - alpha + alpha * anomaly)
    refined[~valid_mask] = 0.0
    refined = normalize_valid_area(refined, valid_mask, p_low=1, p_high=99)
    return refined.astype(np.float32)


def fuse_for_low_density(cam, anomaly, valid_mask, alpha=0.55):
    cam = cam.astype(np.float32)
    anomaly = anomaly.astype(np.float32)

    fused = (1.0 - alpha) * cam + alpha * anomaly
    fused[~valid_mask] = 0.0
    fused = normalize_valid_area(fused, valid_mask, p_low=1, p_high=99)
    return fused.astype(np.float32)


def physics_refine_cam(
    cam,
    coverage_map,
    ranking_map,
    anomaly,
    valid_mask,
    cam_weight=0.55,
    coverage_weight=0.20,
    ranking_weight=0.15,
    anomaly_weight=0.10,
):
    cam = cam.astype(np.float32)
    fused = (
        cam_weight * cam
        + coverage_weight * coverage_map.astype(np.float32)
        + ranking_weight * ranking_map.astype(np.float32)
        + anomaly_weight * anomaly.astype(np.float32)
    )
    fused[~valid_mask] = 0.0
    fused = normalize_valid_area(fused, valid_mask, p_low=1, p_high=99)
    return fused.astype(np.float32)


def low_density_physics_fuse(
    cam,
    ranking_map,
    anomaly_low,
    valid_mask,
    cam_weight=0.40,
    ranking_weight=0.25,
    anomaly_weight=0.35,
):
    fused = (
        cam_weight * cam.astype(np.float32)
        + ranking_weight * ranking_map.astype(np.float32)
        + anomaly_weight * anomaly_low.astype(np.float32)
    )
    fused[~valid_mask] = 0.0
    fused = normalize_valid_area(fused, valid_mask, p_low=1, p_high=99)
    return fused.astype(np.float32)


def suppress_negative_cam(pos_cam, neg_cam, valid_mask, lambda_neg=0.3):
    out = pos_cam.astype(np.float32) - lambda_neg * neg_cam.astype(np.float32)
    out[out < 0] = 0.0
    out[~valid_mask] = 0.0
    out = normalize_valid_area(out, valid_mask, p_low=1, p_high=99)
    return out.astype(np.float32)


def overlay_cam(rgb_image, cam):
    cam = cam.astype(np.float32)
    cam = cam - cam.min()
    cam = cam / max(cam.max(), 1e-6)

    heatmap = cv2.applyColorMap(np.uint8(cam * 255), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    rgb = rgb_image.astype(np.float32) / 255.0
    vis = 0.45 * heatmap + 0.55 * rgb
    vis = np.clip(vis, 0, 1)
    return np.uint8(vis * 255)


def save_gray_png(arr, save_path):
    arr = arr.astype(np.float32)
    arr = arr - arr.min()
    arr = arr / max(arr.max(), 1e-6)
    Image.fromarray(np.uint8(arr * 255)).save(save_path)


# =====================================================
# 3. CLIP / Prompt utils
# =====================================================

def reshape_transform(tensor, height=14, width=14):
    tensor = tensor.permute(1, 0, 2)
    result = tensor[:, 1:, :].reshape(
        tensor.size(0),
        height,
        width,
        tensor.size(2),
    )
    result = result.transpose(2, 3).transpose(1, 2)
    return result


class ClipOutputTarget:
    def __init__(self, category):
        self.category = category

    def __call__(self, model_output):
        if len(model_output.shape) == 1:
            return model_output[self.category]
        return model_output[:, self.category]


def build_class_feature(model, prompts, device):
    tokens = clip.tokenize(prompts, truncate=True).to(device)
    with torch.no_grad():
        features = model.encode_text(tokens)
        features = features / features.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        feature = features.mean(dim=0)
        feature = feature / feature.norm().clamp_min(1e-6)
    return feature


def build_prompt_level_features(model, prompts, device):
    tokens = clip.tokenize(prompts, truncate=True).to(device)
    with torch.no_grad():
        features = model.encode_text(tokens)
        features = features / features.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    return features


def build_text_features_from_meta(model, meta, device):
    class_names = meta["class_names"]
    prompt_dict = meta["prompt_dict"]

    text_features = []
    print("=" * 80)
    print("Building Average Text Features")
    print("=" * 80)

    for idx, class_name in enumerate(class_names):
        prompts = prompt_dict[class_name]
        print(f"[{idx}] {class_name}")
        for p in prompts:
            print(f"  - {p}")

        feature = build_class_feature(model, prompts, device)
        text_features.append(feature)

    text_features = torch.stack(text_features, dim=0)
    print(f"Text features shape: {text_features.shape}")
    print("=" * 80)
    return text_features


def build_prompt_features_from_meta(model, meta, positive_class, background_class, device):
    prompt_dict = meta["prompt_dict"]

    if positive_class not in prompt_dict:
        raise KeyError(f"Positive class '{positive_class}' not found in prompt_dict.")

    positive_prompts = prompt_dict[positive_class]

    if background_class in prompt_dict:
        negative_prompts = prompt_dict[background_class]
    else:
        negative_prompts = []

    pos_features = build_prompt_level_features(model, positive_prompts, device)
    neg_features = build_prompt_level_features(model, negative_prompts, device) if len(negative_prompts) > 0 else None

    return positive_prompts, pos_features, negative_prompts, neg_features


def extract_patch_tokens_and_cls(model, image_tensor, H, W):
    with torch.no_grad():
        image_tokens, _ = model.encode_image(image_tensor, H, W)
        last_block = model.visual.transformer.resblocks[model.visual.transformer.layers - 1]
        image_tokens, _ = last_block(image_tokens)
        image_tokens = image_tokens.permute(1, 0, 2)
        image_tokens = model.visual.ln_post(image_tokens)

        cls_feature = image_tokens[:, 0, :]
        patch_tokens = image_tokens[:, 1:, :]

        if model.visual.proj is not None:
            cls_feature = cls_feature @ model.visual.proj
            patch_tokens = patch_tokens @ model.visual.proj

        cls_feature = cls_feature / cls_feature.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        patch_tokens = patch_tokens / patch_tokens.norm(dim=-1, keepdim=True).clamp_min(1e-6)

    return cls_feature, patch_tokens


def compute_prompt_similarities(model, image_tensor, prompt_features, H, W):
    cls_feature, _ = extract_patch_tokens_and_cls(model, image_tensor, H, W)
    prompt_features = prompt_features.to(device=cls_feature.device, dtype=cls_feature.dtype)
    sims = (prompt_features @ cls_feature[0]).detach()
    return sims


def compute_clip_image_probs(model, image_tensor, text_features, H, W):
    with torch.no_grad():
        _, patch_tokens = extract_patch_tokens_and_cls(model, image_tensor, H, W)
        image_features = patch_tokens.mean(dim=1)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        text_features = text_features.to(device=image_features.device, dtype=image_features.dtype)
        logits = model.logit_scale.exp() * image_features @ text_features.t()
        probs = torch.softmax(logits, dim=-1)[0]
    return probs.detach().float().cpu().numpy()


# =====================================================
# 4. GradCAM utils
# =====================================================

def attention_refine_cam(grayscale_cam, attn_weight_list, attn_weight_last, H, W):
    raw = grayscale_cam.astype(np.float32)
    try:
        attn_weight_list.append(attn_weight_last)
        attn_weight = [aw[:, 1:, 1:] for aw in attn_weight_list]
        attn_weight = torch.stack(attn_weight, dim=0)[-8:]
        attn_weight = torch.mean(attn_weight, dim=0)[0].detach().float().cpu()
        flat_cam = torch.from_numpy(grayscale_cam).float().view(-1, 1)

        if attn_weight.shape[0] != flat_cam.shape[0]:
            return raw

        trans_mat = attn_weight / torch.sum(attn_weight, dim=0, keepdim=True).clamp_min(1e-6)
        trans_mat = trans_mat / torch.sum(trans_mat, dim=1, keepdim=True).clamp_min(1e-6)
        trans_mat = (trans_mat + trans_mat.t()) / 2.0
        trans_mat = torch.matmul(trans_mat, trans_mat)

        refined = torch.matmul(trans_mat, flat_cam).reshape(H // 16, W // 16)
        refined = refined.numpy().astype(np.float32)
        refined = refined - refined.min()
        refined = refined / max(refined.max(), 1e-6)
        return refined
    except Exception:
        return raw


def generate_single_cam(model, cam_extractor, image_tensor, text_features, target_index, H, W):
    image_tokens, attn_weight_list = model.encode_image(image_tensor, H, W)
    image_tokens.requires_grad_(True)

    input_tensor = [image_tokens, text_features, H, W]

    cam_result = cam_extractor(
        input_tensor=input_tensor,
        targets=[ClipOutputTarget(target_index)],
        target_size=None,
    )

    if isinstance(cam_result, tuple) and len(cam_result) == 3:
        grayscale_cam, _, attn_weight_last = cam_result
        grayscale_cam = grayscale_cam[0]
        attn_refined = attention_refine_cam(
            grayscale_cam=grayscale_cam,
            attn_weight_list=attn_weight_list,
            attn_weight_last=attn_weight_last,
            H=H,
            W=W,
        )
    else:
        grayscale_cam = cam_result[0]
        attn_refined = grayscale_cam

    raw_highres = scale_cam_image([grayscale_cam], (W, H))[0].astype(np.float32)
    attn_highres = scale_cam_image([attn_refined], (W, H))[0].astype(np.float32)

    raw_highres = raw_highres - raw_highres.min()
    raw_highres = raw_highres / max(raw_highres.max(), 1e-6)
    attn_highres = attn_highres - attn_highres.min()
    attn_highres = attn_highres / max(attn_highres.max(), 1e-6)

    return raw_highres.astype(np.float32), attn_highres.astype(np.float32)


def generate_prompt_cam(model, cam_extractor, image_tensor, pos_feature, neg_feature, H, W):
    if neg_feature is None:
        neg_feature = torch.zeros_like(pos_feature)
    text_features = torch.stack([neg_feature, pos_feature], dim=0)
    text_features = text_features / text_features.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    return generate_single_cam(model, cam_extractor, image_tensor, text_features, 1, H, W)


def fuse_prompt_cams(cams, weights=None, mode="weighted"):
    cams = np.stack(cams, axis=0).astype(np.float32)

    if mode == "mean":
        fused = cams.mean(axis=0)
    elif mode == "max":
        fused = cams.max(axis=0)
    elif mode == "mean_max":
        fused = 0.7 * cams.mean(axis=0) + 0.3 * cams.max(axis=0)
    elif mode == "weighted":
        if weights is None:
            fused = cams.mean(axis=0)
        else:
            weights = np.asarray(weights, dtype=np.float32)
            weights = weights / max(weights.sum(), 1e-6)
            fused = (cams * weights[:, None, None]).sum(axis=0)
    else:
        raise ValueError(f"Unknown prompt fusion mode: {mode}")

    fused = fused - fused.min()
    fused = fused / max(fused.max(), 1e-6)
    return fused.astype(np.float32)


def generate_dynamic_prompt_cam(model, cam_extractor, image_tensor, pos_prompt_features, neg_prompt_features, H, W, topk=5, temperature=10.0, mode="weighted"):
    similarities = compute_prompt_similarities(model, image_tensor, pos_prompt_features, H, W)
    k = min(topk, pos_prompt_features.shape[0])
    topk_values, topk_indices = torch.topk(similarities, k=k, largest=True)
    weights = torch.softmax(topk_values * temperature, dim=0)

    if neg_prompt_features is not None:
        neg_feature = neg_prompt_features.mean(dim=0)
        neg_feature = neg_feature / neg_feature.norm().clamp_min(1e-6)
    else:
        neg_feature = None

    raw_cams, attn_cams = [], []
    for idx in topk_indices:
        pos_feature = pos_prompt_features[idx]
        pos_feature = pos_feature / pos_feature.norm().clamp_min(1e-6)
        raw_cam, attn_cam = generate_prompt_cam(model, cam_extractor, image_tensor, pos_feature, neg_feature, H, W)
        raw_cams.append(raw_cam)
        attn_cams.append(attn_cam)

    weights_np = weights.detach().float().cpu().numpy()
    raw_fused = fuse_prompt_cams(raw_cams, weights_np, mode=mode)
    attn_fused = fuse_prompt_cams(attn_cams, weights_np, mode=mode)

    debug = {
        "similarities": similarities.detach().float().cpu().numpy(),
        "topk_indices": topk_indices.detach().cpu().numpy(),
        "topk_weights": weights_np,
    }
    return raw_fused, attn_fused, debug


def generate_negative_cam(model, cam_extractor, image_tensor, avg_text_features, neg_prompt_features, H, W, background_index=0, topk=3):
    if neg_prompt_features is None or neg_prompt_features.shape[0] == 0:
        raw_cam, attn_cam = generate_single_cam(model, cam_extractor, image_tensor, avg_text_features, background_index, H, W)
        return raw_cam, attn_cam, {
            "negative_indices": np.array([], dtype=np.int64),
            "negative_weights": np.array([], dtype=np.float32),
            "negative_similarities": np.array([], dtype=np.float32),
        }

    similarities = compute_prompt_similarities(model, image_tensor, neg_prompt_features, H, W)
    k = min(topk, neg_prompt_features.shape[0])
    topk_values, topk_indices = torch.topk(similarities, k=k, largest=True)
    weights = torch.softmax(topk_values * PROMPT_TEMPERATURE, dim=0)

    positive_avg = avg_text_features[1] if avg_text_features.shape[0] > 1 else torch.zeros_like(neg_prompt_features[0])

    raw_cams, attn_cams = [], []
    for idx in topk_indices:
        neg_feature = neg_prompt_features[idx]
        neg_feature = neg_feature / neg_feature.norm().clamp_min(1e-6)
        text_features = torch.stack([neg_feature, positive_avg], dim=0)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        raw_cam, attn_cam = generate_single_cam(model, cam_extractor, image_tensor, text_features, 0, H, W)
        raw_cams.append(raw_cam)
        attn_cams.append(attn_cam)

    weights_np = weights.detach().float().cpu().numpy()
    raw_fused = fuse_prompt_cams(raw_cams, weights_np, mode="weighted")
    attn_fused = fuse_prompt_cams(attn_cams, weights_np, mode="weighted")

    debug = {
        "negative_indices": topk_indices.detach().cpu().numpy(),
        "negative_weights": weights_np,
        "negative_similarities": similarities.detach().float().cpu().numpy(),
    }
    return raw_fused, attn_fused, debug


# =====================================================
# 5. Main
# =====================================================

def _render_prompt_templates(templates, class_name):
    prompts = []
    for t in templates or []:
        if "{}" in t:
            prompts.append(t.format(class_name))
        else:
            prompts.append(
                t.replace("{class_name}", class_name)
                 .replace("{category}", class_name)
                 .replace("{target}", class_name)
            )
    return prompts


def load_meta_flexible(meta_path, lora_path):
    """
    兼容两种格式：
    1) 旧版：best_cam_meta.pt
    2) 新版：best_local_auprc_lora.json / config.json

    返回的 meta 字段尽量保持与旧脚本一致：
    model_name, class_names, class_to_idx, prompt_dict,
    lora_r, lora_alpha, lora_dropout, lora_target_modules, lora_target_layers
    """
    candidate_paths = []
    if meta_path is not None:
        candidate_paths.append(Path(meta_path))

    lora_path = Path(lora_path)
    candidate_paths.extend([
        lora_path.with_suffix('.json'),
        lora_path.parent.parent / 'config.json',
        lora_path.parent / 'best_cam_meta.pt',
    ])

    payload = None
    used_path = None
    for p in candidate_paths:
        if p is None or not p.exists():
            continue
        used_path = p
        if p.suffix.lower() == '.json':
            with open(p, 'r', encoding='utf-8') as f:
                payload = json.load(f)
        else:
            payload = torch.load(str(p), map_location='cpu')
        break

    if payload is None:
        raise FileNotFoundError(
            'Cannot find meta/config file. Tried: ' + ', '.join(str(p) for p in candidate_paths)
        )

    if isinstance(payload, dict) and 'class_names' in payload and 'prompt_dict' in payload:
        # V16 的 best_local_auprc_lora.json 通常把 LoRA 配置放在
        # payload["config"] 中，而 class_names / class_to_idx / prompt_dict
        # 保存在顶层。这里仅将模型构建所需字段展开到 meta 顶层，
        # 保持后续原始 CAM 生成代码完全不变。
        meta = dict(payload)
        nested_cfg = payload.get('config', {})

        if isinstance(nested_cfg, dict):
            for key in (
                'model_name',
                'lora_r',
                'lora_alpha',
                'lora_dropout',
                'lora_target_modules',
                'lora_target_layers',
            ):
                if key not in meta and key in nested_cfg:
                    meta[key] = nested_cfg[key]

        # 个别版本可能没有显式保存 class_to_idx，按 class_names 顺序补齐。
        if 'class_to_idx' not in meta:
            meta['class_to_idx'] = {
                name: idx for idx, name in enumerate(meta['class_names'])
            }

        required_lora_keys = (
            'lora_r',
            'lora_alpha',
            'lora_dropout',
            'lora_target_modules',
            'lora_target_layers',
        )
        missing_lora_keys = [
            key for key in required_lora_keys if key not in meta
        ]
        if missing_lora_keys:
            raise KeyError(
                'Meta/config missing required LoRA fields: '
                f'{missing_lora_keys}. Source: {used_path}'
            )

        meta['_meta_source'] = str(used_path)
        return meta

    cfg = payload.get('config', payload) if isinstance(payload, dict) else {}
    if not isinstance(cfg, dict):
        raise TypeError(f'Unsupported meta/config format from {used_path}: {type(payload)}')

    positive_class = cfg.get('positive_class', POSITIVE_CLASS)
    background_class = cfg.get('background_class', BACKGROUND_CLASS)

    positive_templates = cfg.get('positive_templates', [
        'a satellite image showing {}',
        'a remote sensing image containing {}',
        'an aerial image of {}',
    ])
    negative_templates = cfg.get('negative_templates', [
        'a satellite image of {}',
        'a remote sensing image of {}',
        'an aerial image of {}',
    ])

    prompt_dict = {
        background_class: _render_prompt_templates(negative_templates, background_class),
        positive_class: _render_prompt_templates(positive_templates, positive_class),
    }

    class_names = cfg.get('class_names', [background_class, positive_class])
    if positive_class not in class_names:
        class_names.append(positive_class)
    if background_class not in class_names:
        class_names.insert(0, background_class)
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}

    meta = {
        'model_name': cfg.get('model_name', MODEL_NAME_FALLBACK),
        'class_names': class_names,
        'class_to_idx': class_to_idx,
        'prompt_dict': prompt_dict,
        'lora_r': cfg.get('lora_r', 4),
        'lora_alpha': cfg.get('lora_alpha', 1.0),
        'lora_dropout': cfg.get('lora_dropout', 0.0),
        'lora_target_modules': cfg.get('lora_target_modules', ['q', 'k']),
        'lora_target_layers': cfg.get('lora_target_layers', []),
        '_meta_source': str(used_path),
    }
    return meta


def load_lora_weights_flexible(model, lora_path, strict=False):
    """
    兼容旧版 LoRA 权重和新版 best_local_auprc_lora.pt。
    只修改权重读取逻辑，不改变其余 CAM 生成流程。
    """
    lora_path = Path(lora_path)
    if not lora_path.exists():
        raise FileNotFoundError(f'LORA_PATH not found: {lora_path}')

    try:
        payload = torch.load(str(lora_path), map_location='cpu', weights_only=False)
    except TypeError:
        payload = torch.load(str(lora_path), map_location='cpu')

    state = payload
    if isinstance(payload, dict):
        for key in ('state_dict', 'model_state', 'model', 'lora_state_dict'):
            if key in payload and isinstance(payload[key], dict):
                state = payload[key]
                break

    if not isinstance(state, dict):
        raise TypeError(f'Unsupported checkpoint format: {type(state)!r}')

    def strip_prefix(name):
        for prefix in ('module.', 'model.', 'clip_model.'):
            if name.startswith(prefix):
                return name[len(prefix):]
        return name

    cleaned = {}
    for k, v in state.items():
        if torch.is_tensor(v):
            cleaned[strip_prefix(k)] = v

    model_keys = set(model.state_dict().keys())
    matched = model_keys.intersection(cleaned.keys())

    if len(matched) == 0:
        # 回退到原始工具，兼容旧版保存方式
        print('[Info] No direct key match. Fallback to load_lora_weights(...)')
        return load_lora_weights(model, str(lora_path), strict=strict)

    incompatible = model.load_state_dict(cleaned, strict=strict)
    print('=' * 80)
    print(f'Flexible LoRA loaded from: {lora_path}')
    print(f'Matched tensors: {len(matched)}')
    print(f'Missing keys: {len(incompatible.missing_keys)}')
    print(f'Unexpected keys: {len(incompatible.unexpected_keys)}')
    print('=' * 80)
    return model


def build_parser():
    parser = argparse.ArgumentParser(
        description="Generate V16 CAMs with dynamic prompt, negative suppression and physics refinement."
    )
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--enh-root", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--meta-path", default="")
    parser.add_argument("--split", default="test")
    parser.add_argument("--split-file", default="")
    parser.add_argument("--image-root", default="")
    parser.add_argument("--nodata-root", default="")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--positive-class", default=POSITIVE_CLASS)
    parser.add_argument("--background-class", default=BACKGROUND_CLASS)
    parser.add_argument("--input-size", type=int, default=INPUT_SIZE)
    parser.add_argument("--device", default=DEVICE)
    parser.add_argument("--process-only-positive", action="store_true")
    parser.add_argument("--save-png", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--prompt-topk", type=int, default=PROMPT_TOPK)
    parser.add_argument("--prompt-temperature", type=float, default=PROMPT_TEMPERATURE)
    parser.add_argument("--prompt-fusion-mode", default=PROMPT_FUSION_MODE, choices=["weighted", "mean", "max", "mean_max"])
    parser.add_argument("--negative-prompt-topk", type=int, default=NEGATIVE_PROMPT_TOPK)
    parser.add_argument("--negative-cam-lambda", type=float, default=NEGATIVE_CAM_LAMBDA)
    parser.add_argument("--use-dynamic-prompt-fusion", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--use-negative-cam-suppression", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--overwrite", action="store_true", help="Accepted for command compatibility; existing CAMs are overwritten.")
    parser.add_argument("--batch-size", type=int, default=1, help="Accepted for command compatibility; this script processes images one by one.")
    parser.add_argument("--num-workers", type=int, default=0, help="Accepted for command compatibility.")
    return parser


def configure_from_args(args):
    global DATA_ROOT, SPLIT_NAME, SPLIT_FILE, ROOT_DIR, LORA_PATH, META_PATH, CAM_OUT_DIR
    global IMAGE_ROOT, NODATA_ROOT, ENH_ROOT, POSITIVE_CLASS, BACKGROUND_CLASS
    global INPUT_SIZE, DEVICE, PROCESS_ONLY_POSITIVE, SAVE_PNG
    global USE_DYNAMIC_PROMPT_FUSION, PROMPT_TOPK, PROMPT_TEMPERATURE, PROMPT_FUSION_MODE
    global USE_NEGATIVE_CAM_SUPPRESSION, NEGATIVE_CAM_LAMBDA, NEGATIVE_PROMPT_TOPK

    DATA_ROOT = args.data_root
    ENH_ROOT = args.enh_root
    LORA_PATH = args.checkpoint
    META_PATH = args.meta_path or str(Path(args.checkpoint).with_suffix(".json"))
    SPLIT_NAME = args.split
    SPLIT_FILE = args.split_file or f"{DATA_ROOT}/ImageSets/Main/{SPLIT_NAME}.txt"
    ROOT_DIR = str(Path(args.checkpoint).parent.parent)
    CAM_OUT_DIR = args.output_dir
    IMAGE_ROOT = args.image_root or f"{DATA_ROOT}/JPEGImages"
    NODATA_ROOT = args.nodata_root or f"{DATA_ROOT}/nodata_masks"
    POSITIVE_CLASS = args.positive_class
    BACKGROUND_CLASS = args.background_class
    INPUT_SIZE = args.input_size
    DEVICE = args.device
    if DEVICE == "cuda" and not torch.cuda.is_available():
        print("[Warning] CUDA unavailable; falling back to CPU.")
        DEVICE = "cpu"
    PROCESS_ONLY_POSITIVE = args.process_only_positive
    SAVE_PNG = args.save_png
    USE_DYNAMIC_PROMPT_FUSION = args.use_dynamic_prompt_fusion
    PROMPT_TOPK = args.prompt_topk
    PROMPT_TEMPERATURE = args.prompt_temperature
    PROMPT_FUSION_MODE = args.prompt_fusion_mode
    USE_NEGATIVE_CAM_SUPPRESSION = args.use_negative_cam_suppression
    NEGATIVE_CAM_LAMBDA = args.negative_cam_lambda
    NEGATIVE_PROMPT_TOPK = args.negative_prompt_topk


def main():
    args = build_parser().parse_args()
    configure_from_args(args)

    out_dir = Path(CAM_OUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    npy_dir = out_dir / "npy"
    png_raw_dir = out_dir / "png_raw"
    png_attn_dir = out_dir / "png_attn"
    png_dynamic_dir = out_dir / "png_dynamic_prompt"
    png_negative_dir = out_dir / "png_negative"
    png_suppressed_dir = out_dir / "png_suppressed"
    png_physics_dir = out_dir / "png_physics_refined"
    png_low_dir = out_dir / "png_low_density"
    png_anomaly_dir = out_dir / "png_anomaly"
    png_coverage_dir = out_dir / "png_coverage"
    png_ranking_dir = out_dir / "png_ranking"

    for p in [
        npy_dir, png_raw_dir, png_attn_dir, png_dynamic_dir, png_negative_dir,
        png_suppressed_dir, png_physics_dir, png_low_dir, png_anomaly_dir,
        png_coverage_dir, png_ranking_dir,
    ]:
        p.mkdir(parents=True, exist_ok=True)

    if not Path(LORA_PATH).exists():
        raise FileNotFoundError(f"LORA_PATH not found: {LORA_PATH}")

    meta = load_meta_flexible(META_PATH, LORA_PATH)
    model_name = meta.get("model_name", MODEL_NAME_FALLBACK)
    class_names = meta["class_names"]
    class_to_idx = meta["class_to_idx"]

    if POSITIVE_CLASS not in class_to_idx:
        raise ValueError(f"POSITIVE_CLASS '{POSITIVE_CLASS}' not found in class_to_idx: {class_to_idx}")

    target_index = class_to_idx[POSITIVE_CLASS]
    background_index = class_to_idx.get(BACKGROUND_CLASS, 0)

    print("=" * 80)
    print("Generate CAM V2: Dynamic Prompt + Negative Suppression + Physics Refinement")
    print("=" * 80)
    print(f"DEVICE: {DEVICE}")
    print(f"MODEL_NAME: {model_name}")
    print(f"DATA_ROOT: {DATA_ROOT}")
    print(f"SPLIT_FILE: {SPLIT_FILE}")
    print(f"LORA_PATH: {LORA_PATH}")
    print(f"META_PATH: {meta.get('_meta_source', META_PATH)}")
    print(f"CAM_OUT_DIR: {CAM_OUT_DIR}")
    print(f"ENH_ROOT: {ENH_ROOT}")
    print(f"INPUT_SIZE: {INPUT_SIZE}")
    print(f"TARGET_INDEX: {target_index}")
    print(f"USE_DYNAMIC_PROMPT_FUSION: {USE_DYNAMIC_PROMPT_FUSION}")
    print(f"PROMPT_TOPK: {PROMPT_TOPK}")
    print(f"USE_NEGATIVE_CAM_SUPPRESSION: {USE_NEGATIVE_CAM_SUPPRESSION}")
    print(f"NEGATIVE_CAM_LAMBDA: {NEGATIVE_CAM_LAMBDA}")
    print("=" * 80)

    model, _ = clip.load(model_name, device=DEVICE)
    if DEVICE == "cuda":
        model = model.float()

    model = inject_lora(
        model=model,
        r=meta["lora_r"],
        lora_alpha=meta["lora_alpha"],
        lora_dropout=meta["lora_dropout"],
        target_modules=meta["lora_target_modules"],
        target_layers=meta["lora_target_layers"],
        verbose=True,
    )

    model = load_lora_weights_flexible(model, LORA_PATH, strict=False)
    model.eval()
    for param in model.parameters():
        param.requires_grad = False

    avg_text_features = build_text_features_from_meta(model, meta, DEVICE).to(DEVICE)
    positive_prompts, pos_prompt_features, negative_prompts, neg_prompt_features = build_prompt_features_from_meta(
        model=model,
        meta=meta,
        positive_class=POSITIVE_CLASS,
        background_class=BACKGROUND_CLASS,
        device=DEVICE,
    )

    target_layer = model.visual.transformer.resblocks[-1].ln_1
    cam_extractor = GradCAM(
        model=model,
        target_layers=[target_layer],
        reshape_transform=reshape_transform,
    )

    transform = build_clip_transform(INPUT_SIZE)
    image_ids = load_split(SPLIT_FILE)

    skipped = 0
    no_enh_count = 0

    for image_id in tqdm(image_ids, desc="Generating CAM"):
        if PROCESS_ONLY_POSITIVE and not has_positive_label(DATA_ROOT, image_id, POSITIVE_CLASS):
            skipped += 1
            continue

        image_path = find_file(IMAGE_ROOT, image_id, IMAGE_EXTS)
        if image_path is None:
            print(f"[Warning] image not found: {image_id}")
            skipped += 1
            continue

        pil_image = Image.open(image_path).convert("RGB")
        ori_w, ori_h = pil_image.size
        rgb_np = np.array(pil_image)

        valid_mask_ori = read_valid_mask(image_id, ori_w, ori_h)
        enh_ori = read_enh_array(image_id=image_id, width=ori_w, height=ori_h, valid_mask=valid_mask_ori)

        if enh_ori is None:
            no_enh_count += 1
            enh_ori = np.array(pil_image.convert("L")).astype(np.float32)
            enh_ori[~valid_mask_ori] = np.nan

        enh_norm_ori = normalize_valid_area(enh_ori, valid_mask_ori, p_low=1, p_high=99)
        coverage_map = build_coverage_map(enh_norm_ori, valid_mask_ori, percentile=COVERAGE_PERCENTILE)
        ranking_map = build_ranking_map(enh_ori, valid_mask_ori)
        anomaly_ori = compute_local_anomaly(enh_ori, valid_mask_ori, kernel_size=LOCAL_ANOMALY_KERNEL)
        anomaly_low_ori = compute_local_anomaly(enh_ori, valid_mask_ori, kernel_size=LOW_DENSITY_ANOMALY_KERNEL)

        input_tensor = transform(pil_image).unsqueeze(0).to(DEVICE)

        raw_cam, attn_cam = generate_single_cam(
            model=model,
            cam_extractor=cam_extractor,
            image_tensor=input_tensor,
            text_features=avg_text_features,
            target_index=target_index,
            H=INPUT_SIZE,
            W=INPUT_SIZE,
        )

        if USE_DYNAMIC_PROMPT_FUSION:
            dynamic_raw, dynamic_attn, prompt_debug = generate_dynamic_prompt_cam(
                model=model,
                cam_extractor=cam_extractor,
                image_tensor=input_tensor,
                pos_prompt_features=pos_prompt_features,
                neg_prompt_features=neg_prompt_features,
                H=INPUT_SIZE,
                W=INPUT_SIZE,
                topk=PROMPT_TOPK,
                temperature=PROMPT_TEMPERATURE,
                mode=PROMPT_FUSION_MODE,
            )
        else:
            dynamic_raw, dynamic_attn = raw_cam, attn_cam
            k = min(PROMPT_TOPK, len(positive_prompts))
            prompt_debug = {
                "similarities": np.zeros(len(positive_prompts), dtype=np.float32),
                "topk_indices": np.arange(k),
                "topk_weights": np.ones(k, dtype=np.float32) / max(1, k),
            }

        if USE_NEGATIVE_CAM_SUPPRESSION:
            neg_raw, neg_attn, neg_debug = generate_negative_cam(
                model=model,
                cam_extractor=cam_extractor,
                image_tensor=input_tensor,
                avg_text_features=avg_text_features,
                neg_prompt_features=neg_prompt_features,
                H=INPUT_SIZE,
                W=INPUT_SIZE,
                background_index=background_index,
                topk=NEGATIVE_PROMPT_TOPK,
            )
        else:
            neg_raw = np.zeros_like(raw_cam)
            neg_attn = np.zeros_like(attn_cam)
            neg_debug = {
                "negative_indices": np.array([], dtype=np.int64),
                "negative_weights": np.array([], dtype=np.float32),
                "negative_similarities": np.array([], dtype=np.float32),
            }

        def resize_cam_to_ori(cam):
            if cam.shape != (ori_h, ori_w):
                return cv2.resize(cam, (ori_w, ori_h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
            return cam.astype(np.float32)

        raw_cam_ori = resize_cam_to_ori(raw_cam)
        attn_cam_ori = resize_cam_to_ori(attn_cam)
        dynamic_raw_ori = resize_cam_to_ori(dynamic_raw)
        dynamic_attn_ori = resize_cam_to_ori(dynamic_attn)
        neg_attn_ori = resize_cam_to_ori(neg_attn)

        for cam_arr in [raw_cam_ori, attn_cam_ori, dynamic_raw_ori, dynamic_attn_ori, neg_attn_ori]:
            cam_arr[~valid_mask_ori] = 0.0

        if NORMALIZE_CAM_BY_VALID:
            raw_cam_ori = normalize_valid_area(raw_cam_ori, valid_mask_ori, p_low=1, p_high=99)
            attn_cam_ori = normalize_valid_area(attn_cam_ori, valid_mask_ori, p_low=1, p_high=99)
            dynamic_raw_ori = normalize_valid_area(dynamic_raw_ori, valid_mask_ori, p_low=1, p_high=99)
            dynamic_attn_ori = normalize_valid_area(dynamic_attn_ori, valid_mask_ori, p_low=1, p_high=99)
            neg_attn_ori = normalize_valid_area(neg_attn_ori, valid_mask_ori, p_low=1, p_high=99)

        if USE_NEGATIVE_CAM_SUPPRESSION:
            suppressed_cam = suppress_negative_cam(dynamic_attn_ori, neg_attn_ori, valid_mask_ori, lambda_neg=NEGATIVE_CAM_LAMBDA)
        else:
            suppressed_cam = dynamic_attn_ori

        enh_refined = enh_soft_refine_cam(attn_cam_ori, anomaly_ori, valid_mask_ori, alpha=ENH_ALPHA)
        physics_refined = physics_refine_cam(
            cam=suppressed_cam,
            coverage_map=coverage_map,
            ranking_map=ranking_map,
            anomaly=anomaly_ori,
            valid_mask=valid_mask_ori,
            cam_weight=PHYSICS_CAM_WEIGHT,
            coverage_weight=PHYSICS_COVERAGE_WEIGHT,
            ranking_weight=PHYSICS_RANKING_WEIGHT,
            anomaly_weight=PHYSICS_ANOMALY_WEIGHT,
        )
        low_density_refined = low_density_physics_fuse(
            cam=suppressed_cam,
            ranking_map=ranking_map,
            anomaly_low=anomaly_low_ori,
            valid_mask=valid_mask_ori,
            cam_weight=LOW_CAM_WEIGHT,
            ranking_weight=LOW_RANKING_WEIGHT,
            anomaly_weight=LOW_ANOMALY_WEIGHT,
        )

        probs = compute_clip_image_probs(model, input_tensor, avg_text_features, INPUT_SIZE, INPUT_SIZE)
        plume_prob = float(probs[target_index])

        selected_prompt_indices = prompt_debug["topk_indices"].astype(np.int64)
        selected_prompts = [positive_prompts[int(i)] for i in selected_prompt_indices]

        save_data = {
            "image_id": image_id,
            "raw_highres": raw_cam_ori.astype(np.float32),
            "attn_highres": attn_cam_ori.astype(np.float32),
            "dynamic_prompt_raw_highres": dynamic_raw_ori.astype(np.float32),
            "dynamic_prompt_highres": dynamic_attn_ori.astype(np.float32),
            "negative_highres": neg_attn_ori.astype(np.float32),
            "suppressed_highres": suppressed_cam.astype(np.float32),
            "enh_refined_highres": enh_refined.astype(np.float32),
            "physics_refined_highres": physics_refined.astype(np.float32),
            "low_density_refined_highres": low_density_refined.astype(np.float32),
            "coverage_map": coverage_map.astype(np.float32),
            "ranking_map": ranking_map.astype(np.float32),
            "anomaly": anomaly_ori.astype(np.float32),
            "anomaly_low": anomaly_low_ori.astype(np.float32),
            "enh_norm": enh_norm_ori.astype(np.float32),
            "valid_mask": valid_mask_ori.astype(bool),
            "plume_prob": plume_prob,
            "class_probs": probs.astype(np.float32),
            "class_names": class_names,
            "positive_prompts": positive_prompts,
            "selected_prompt_indices": selected_prompt_indices,
            "selected_prompts": selected_prompts,
            "prompt_similarities": prompt_debug["similarities"].astype(np.float32),
            "prompt_weights": prompt_debug["topk_weights"].astype(np.float32),
            "negative_prompts": negative_prompts,
            "negative_prompt_indices": neg_debug["negative_indices"],
            "negative_prompt_weights": neg_debug["negative_weights"],
            "negative_prompt_similarities": neg_debug["negative_similarities"],
            "source_image_path": str(image_path),
        }

        np.save(npy_dir / f"{image_id}.npy", save_data)

        if SAVE_PNG:
            Image.fromarray(overlay_cam(rgb_np, raw_cam_ori)).save(png_raw_dir / f"{image_id}.png")
            Image.fromarray(overlay_cam(rgb_np, attn_cam_ori)).save(png_attn_dir / f"{image_id}.png")
            Image.fromarray(overlay_cam(rgb_np, dynamic_attn_ori)).save(png_dynamic_dir / f"{image_id}.png")
            Image.fromarray(overlay_cam(rgb_np, neg_attn_ori)).save(png_negative_dir / f"{image_id}.png")
            Image.fromarray(overlay_cam(rgb_np, suppressed_cam)).save(png_suppressed_dir / f"{image_id}.png")
            Image.fromarray(overlay_cam(rgb_np, physics_refined)).save(png_physics_dir / f"{image_id}.png")
            Image.fromarray(overlay_cam(rgb_np, low_density_refined)).save(png_low_dir / f"{image_id}.png")
            save_gray_png(anomaly_ori, png_anomaly_dir / f"{image_id}.png")
            save_gray_png(coverage_map, png_coverage_dir / f"{image_id}.png")
            save_gray_png(ranking_map, png_ranking_dir / f"{image_id}.png")

    print("=" * 80)
    print("CAM generation finished")
    print(f"Total images: {len(image_ids)}")
    print(f"Skipped: {skipped}")
    print(f"No original ENH found: {no_enh_count}")
    print(f"Output dir: {CAM_OUT_DIR}")
    print("=" * 80)


if __name__ == "__main__":
    main()
