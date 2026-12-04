# # datasets/methane_voc.py
#
# import os
# import xml.etree.ElementTree as ET
#
# from PIL import Image
#
# import torch
# from torch.utils.data import Dataset
# # from datasets.prompts import build_prompt
#
# class MethaneVOCDataset(Dataset):
#     """
#     VOC格式 methane plume 数据集
#
#     数据结构：
#
#     dataset/
#     ├── JPEGImages/
#     ├── Annotations/
#     └── ImageSets/
#         └── Main/
#             ├── train.txt
#             ├── val.txt
#             └── test.txt
#     """
#
#     def __init__(
#         self,
#         root_dir,
#         split="train",
#         transform=None,
#         plume_class_name="methane plume",
#
#     ):
#         super().__init__()
#
#         self.root_dir = root_dir
#
#         self.transform = transform
#
#         self.plume_class_name = plume_class_name
#
#         # 图像路径
#         self.image_dir = os.path.join(
#             root_dir,
#             "JPEGImages"
#         )
#
#         # XML路径
#         self.annotation_dir = os.path.join(
#             root_dir,
#             "Annotations"
#         )
#
#         # txt路径
#         split_file = os.path.join(
#             root_dir,
#             "ImageSets",
#             "Main",
#             f"{split}.txt"
#         )
#
#         # 读取样本ID
#         with open(split_file, "r") as f:
#
#             self.image_ids = [
#                 line.strip()
#                 for line in f.readlines()
#             ]
#
#         print("=" * 60)
#         print(f"Methane VOC Dataset")
#         print(f"Split: {split}")
#         print(f"Num Samples: {len(self.image_ids)}")
#         print("=" * 60)
#
#     def __len__(self):
#         return len(self.image_ids)
#
#     def parse_xml_label(self, xml_path):
#         """
#         XML解析
#
#         如果存在 methane plume:
#             label = 1
#
#         否则:
#             label = 0
#         """
#
#         tree = ET.parse(xml_path)
#
#         root = tree.getroot()
#
#         objects = root.findall("object")
#
#         for obj in objects:
#
#             class_name = obj.find("name").text.strip()
#
#             if class_name.lower() == self.plume_class_name.lower():
#
#                 return 1
#
#         return 0
#
#     def __getitem__(self, idx):
#
#         image_id = self.image_ids[idx]
#
#         # 图像路径
#         image_path = os.path.join(
#             self.image_dir,
#             image_id + ".jpg"
#         )
#
#         # XML路径
#         xml_path = os.path.join(
#             self.annotation_dir,
#             image_id + ".xml"
#         )
#
#         # 读取图像
#         image = Image.open(image_path).convert("RGB")
#
#         # label
#         label = self.parse_xml_label(xml_path)
#
#         # prompt = build_prompt(label)
#
#         # transform
#         if self.transform is not None:
#
#             image = self.transform(image)
#
#         # 转tensor
#         label = torch.tensor(
#             label,
#             dtype=torch.long
#         )
#
#         return {
#             "image": image,
#             "label": label,
#             "image_id": image_id,
#         }
# datasets/methane_voc.py

import os
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from PIL import Image

import torch
from torch.utils.data import Dataset


def parse_xml_classes(xml_path):
    """
    解析单个 VOC XML 文件，返回该图像包含的类别名列表。

    如果 XML 不存在，直接返回空列表，表示 background。
    """

    xml_path = Path(xml_path)

    if not xml_path.exists():
        return []

    tree = ET.parse(str(xml_path))
    root = tree.getroot()

    class_names = []

    for obj in root.findall("object"):

        name_node = obj.find("name")

        if name_node is None:
            continue

        if name_node.text is None:
            continue

        class_name = name_node.text.strip().lower()

        if class_name != "":
            class_names.append(class_name)

    return sorted(list(set(class_names)))


def collect_classes_from_xml(annotation_dir):
    """
    扫描整个 Annotations 文件夹，自动收集所有 XML 中出现过的类别名。
    """

    annotation_dir = Path(annotation_dir)

    if not annotation_dir.exists():
        raise FileNotFoundError(f"Annotation dir not found: {annotation_dir}")

    all_classes = set()

    for xml_path in annotation_dir.glob("*.xml"):

        class_names = parse_xml_classes(xml_path)

        for class_name in class_names:
            all_classes.add(class_name)

    return sorted(list(all_classes))


class MethaneVOCDataset(Dataset):
    """
    VOC 格式图像级弱监督数据集。

    支持：
    1. 自动读取 ImageSets/Main/{split}.txt
    2. 自动匹配 jpg / png / tif 等图像后缀
    3. XML 不存在时视为 background
    4. XML 类别名不再写死
    5. 返回 CrossEntropyLoss 可直接使用的单标签 label

    数据结构：

    dataset/
    ├── JPEGImages/
    ├── Annotations/
    └── ImageSets/
        └── Main/
            ├── train.txt
            ├── val.txt
            └── test.txt
    """

    def __init__(
        self,
        root_dir,
        split="train",
        transform=None,
        class_to_idx=None,
        image_exts=(".jpg", ".jpeg", ".png", ".tif", ".tiff"),
        background_class="background",
    ):
        super().__init__()

        self.root_dir = Path(root_dir)
        self.split = split
        self.transform = transform

        self.class_to_idx = class_to_idx
        self.background_class = background_class.lower()

        self.image_exts = tuple([ext.lower() for ext in image_exts])

        self.image_dir = self.root_dir / "JPEGImages"
        self.annotation_dir = self.root_dir / "Annotations"

        # 新增nodata参数
        self.nodata_dir = self.root_dir / "nodata_masks"
        self.mask_exts = (".png", ".jpg", ".jpeg", ".tif", ".tiff")

        split_file = (
            self.root_dir
            / "ImageSets"
            / "Main"
            / f"{split}.txt"
        )

        if not split_file.exists():
            raise FileNotFoundError(f"Split file not found: {split_file}")

        if self.class_to_idx is None:
            raise ValueError("class_to_idx must be provided.")

        if self.background_class not in self.class_to_idx:
            raise ValueError(
                f"background_class '{self.background_class}' "
                f"not found in class_to_idx: {self.class_to_idx}"
            )

        with open(split_file, "r", encoding="utf-8") as f:
            self.image_ids = [
                line.strip()
                for line in f.readlines()
                if line.strip() != ""
            ]

        self.samples = self._build_samples()

        self._print_dataset_info()

    def _find_image_path(self, image_id):
        """
        根据 image_id 自动寻找图像路径。
        支持 jpg / png / tif 等后缀。
        """

        for ext in self.image_exts:

            image_path = self.image_dir / f"{image_id}{ext}"

            if image_path.exists():
                return image_path

        raise FileNotFoundError(
            f"Image not found for id '{image_id}' "
            f"in {self.image_dir}, supported ext: {self.image_exts}"
        )

    # 查找 nodata mask 的函数
    def _find_nodata_path(self, image_id):
        """
        根据 image_id 自动寻找 nodata mask。

        支持：
            .png / .jpg / .tif / .tiff

        nodata mask 要求：
            valid  = 255 或 1
            nodata = 0
        """

        for ext in self.mask_exts:

            mask_path = self.nodata_dir / f"{image_id}{ext}"

            if mask_path.exists():
                return mask_path

        raise FileNotFoundError(
            f"NoData mask not found for id '{image_id}' "
            f"in {self.nodata_dir}"
        )

    def _label_from_xml_classes(self, xml_classes):
        """
        根据 XML 类别名生成单标签分类 label。

        当前用于二分类或单标签多分类：
        - 没有类别：background
        - 有类别：取第一个类别作为该图像标签

        如果后续做多标签分类，可在这里改成 multi-hot。
        """

        if len(xml_classes) == 0:
            label_name = self.background_class
        else:
            known_classes = [
                cls for cls in xml_classes
                if cls in self.class_to_idx
            ]

            if len(known_classes) == 0:
                label_name = self.background_class
            else:
                label_name = known_classes[0]

        label = self.class_to_idx[label_name]

        return label, label_name

    def _build_samples(self):
        """
        预先构建样本列表，方便统计正负样本数量。
        """

        samples = []

        for image_id in self.image_ids:

            image_path = self._find_image_path(image_id)
            xml_path = self.annotation_dir / f"{image_id}.xml"

            xml_classes = parse_xml_classes(xml_path)

            label, label_name = self._label_from_xml_classes(xml_classes)

            # 空值掩码路径
            nodata_path = self._find_nodata_path(image_id)

            samples.append(
                {
                    "image_id": image_id,
                    "image_path": image_path,
                    "xml_path": xml_path,
                    # 空值参数设置
                    "nodata_path": nodata_path,
                    "xml_classes": xml_classes,
                    "label": label,
                    "label_name": label_name,
                }
            )

        return samples

    def _print_dataset_info(self):
        """
        打印数据集基本信息，防止出现全是 background 的情况。
        """

        print("=" * 60)
        print("Methane VOC Dataset")
        print(f"Root: {self.root_dir}")
        print(f"Split: {self.split}")
        print(f"Num Samples: {len(self.samples)}")
        print(f"Class to idx: {self.class_to_idx}")

        class_count = {
            class_name: 0
            for class_name in self.class_to_idx.keys()
        }

        for sample in self.samples:
            class_count[sample["label_name"]] += 1

        print("Class Count:")

        for class_name, count in class_count.items():
            print(f"  {class_name}: {count}")

        print("=" * 60)

    def __len__(self):
        return len(self.samples)

    # def __getitem__(self, idx):
    #
    #     sample = self.samples[idx]
    #
    #     image = Image.open(sample["image_path"]).convert("RGB")
    #
    #     if self.transform is not None:
    #         image = self.transform(image)
    #
    #     label = torch.tensor(
    #         sample["label"],
    #         dtype=torch.long,
    #     )
    #
    #     return {
    #         "image": image,
    #         "label": label,
    #         "image_id": sample["image_id"],
    #         "label_name": sample["label_name"],
    #         # "xml_classes": sample["xml_classes"],
    #         "xml_classes": ",".join(sample["xml_classes"]),
    #     }

    # 增加nodata读取
    def __getitem__(self, idx):

        sample = self.samples[idx]

        # =====================================================
        # 1. 读取 RGB 图像
        # =====================================================

        image = Image.open(sample["image_path"]).convert("RGB")

        # =====================================================
        # 2. 读取 nodata mask
        # =====================================================
        # nodata mask:
        #   有效区域 valid   = 255 或 1
        #   无效区域 nodata = 0
        # =====================================================

        nodata_mask = Image.open(sample["nodata_path"]).convert("L")

        # =====================================================
        # 3. 对 image 使用 CLIP transform
        # =====================================================

        if self.transform is not None:
            image = self.transform(image)

        # =====================================================
        # 4. 处理 nodata mask
        # =====================================================
        # 注意：
        #   mask 不能使用 CLIP Normalize
        #   只需要 resize 到 image 的空间尺寸，并转成 0/1 tensor
        # =====================================================

        if isinstance(image, torch.Tensor):
            _, h, w = image.shape
        else:
            w, h = image.size

        nodata_mask = nodata_mask.resize(
            (w, h),
            resample=Image.NEAREST
        )

        nodata_mask = torch.from_numpy(
            np.array(nodata_mask)
        ).float()

        # 转成 0/1
        nodata_mask = (nodata_mask > 0).float()

        # shape: [1, H, W]
        nodata_mask = nodata_mask.unsqueeze(0)

        # =====================================================
        # 5. label
        # =====================================================

        label = torch.tensor(
            sample["label"],
            dtype=torch.long,
        )

        return {
            "image": image,
            "label": label,
            "image_id": sample["image_id"],
            "label_name": sample["label_name"],
            "xml_classes": ",".join(sample["xml_classes"]),
            "nodata_mask": nodata_mask,
        }