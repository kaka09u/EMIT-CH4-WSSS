# 基于语义与增强证据可靠性建模的甲烷羽流分割

本仓库提供基于图像级弱监督的甲烷羽流分割流程，包括语义定位、类激活图（CAM）生成、可靠性伪标签构建、分割模型训练和评价。

## 流程与入口

| 阶段 | 入口文件 | 功能 |
| --- | --- | --- |
| 语义定位 | `train_localization.py` | 使用图像级标签适配 CLIP。 |
| CAM 生成 | `generate_cam.py` | 生成基于提示词的语义响应及增强证据图。 |
| 伪标签构建 | `generate_pseudo_labels.py` | 构建背景、强前景、弱前景和忽略区域。 |
| 分割训练 | `train_segmentation.py` | 使用伪标签训练双分支分割模型。 |
| 模型评价 | `evaluate_segmentation.py` | 使用参考掩膜评价分割 checkpoint。 |

伪标签编码：背景为 0，强前景为 1，弱前景为 2，忽略区域为 255。

## 目录结构

```text
clip/                  CLIP 实现及 tokenizer 资源
lora/                  LoRA 实现
pytorch_grad_cam/      CAM 实现
localization/          定位模型、损失、数据及训练工具
datasets/              数据集读取代码
models/                分割模型
```

## 运行环境

当前开发环境使用 Python 3.10.20、PyTorch 2.5.1（CUDA 12.1）、torchvision 0.20.1、transformers 5.8.0、NumPy 1.26.4、OpenCV 4.8.1、rasterio 1.4.4 和 Pillow 12.1.1。请在适当的环境中安装各入口所需依赖；使用 GPU 需要兼容的 CUDA 环境。

`clip/bpe_simple_vocab_16e6.txt.gz` 是 tokenizer 资源，应与 CLIP 代码一同保留。本目录不包含模型权重和数据。

## 数据输入

数据加载器使用的数据根目录结构如下：

```text
DATA_ROOT/
├── JPEGImages/
├── Annotations/
├── SegmentationClass/
├── nodata_masks/
└── ImageSets/Main/
    ├── train.txt
    ├── val.txt
    └── test.txt
```

分割阶段还需要 ENH 影像目录、伪标签目录和预训练模型权重。运行时应显式指定输入和输出路径，不应直接沿用原执行环境中的默认路径。

## 入口检查

在本目录下执行：

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python train_localization.py --help
python generate_cam.py --help
python generate_pseudo_labels.py --help
python train_segmentation.py --help
python evaluate_segmentation.py --help
```

五个入口的帮助命令已在开发环境中检查；历史分割 checkpoint 也完成了一次单样本验证。重组后的副本尚未完成论文结果的端到端复现验证。

## 实验来源说明

历史分割 checkpoint 和评价记录可用于对应实验。候选上游 CAM 与伪标签配置已逐像素重现保存的全部训练伪标签，但历史上游完整运行命令未找回。历史训练集与测试集存在来源场景交叉，因此其结果不是来源场景独立测试。

## 许可证与第三方代码

本目录包含根目录 `LICENSE`。公开分发前，需核对 `clip/`、`lora/` 和 `pytorch_grad_cam/` 及其资源各自的来源、许可证和署名要求。预训练权重与数据还受其各自许可证约束。
