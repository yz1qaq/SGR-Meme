# SGR-Meme

[中文](#中文) · [English](#english)

## 中文

### 项目简介

SGR-Meme 是一个基于语义图引导的多模态有害 Meme 检测模型。它使用 Chinese-CLIP 作为视觉与语言编码器，结合图神经网络和注意力机制，融合文本、图像和结构化语义信息，判断 Meme 是否有害及其类别。

本仓库提供[模型代码](meme.py)、[数据加载器](dataset.py)和 [ToxiCN-MM 数据获取说明](DATA/README.md)。任务训练脚本和训练后的 SGR-Meme 权重未包含在此版本中。

### 模型架构

1. Chinese-CLIP 提取文本和图像各自的 CLS 表示，并投影到 512 维。
2. 两层四头 GAT 将每条样本的六个语义字段编码成六个节点。文本和图像各自将 CLS 与这六个节点组成七个 token，并通过两层自注意力得到增强后的 CLS。
3. 路由头根据原始图文表示预测四条路线。路线 0 使用原始图文，路线 1 只增强图像，路线 2 只增强文本，路线 3 同时增强图文。
4. 分类器拼接两个选中的向量，输入维度是 1024。Task 1 和 Task 2 的分类头分别输出 2 类和 5 类的分数。

### 准备数据和编码器

1. 按[数据说明](DATA/README.md)获取原始数据，并为每条样本另行准备六个语义字段。
2. 在仓库根目录执行以下命令，安装依赖并下载 [Chinese-CLIP ViT-B/16](model/README.md)。

```bash
python -m pip install -r requirements.txt
git lfs install
git clone https://huggingface.co/OFA-Sys/chinese-clip-vit-base-patch16 model/chinese-clip-vit-base-patch16
```

### 模型调用示例

在 [config.py](config.py) 中设置 `test_json`、`image_root` 和 `clip_path`。以下示例读取第一条样本，检查分类输出和路由选择的形状。

```python
import torch
from config import cfg
from dataset import MemeDataset
from meme import SGRMeme

cfg.task = "task1"  # "task2" for five classes
data = MemeDataset(cfg.test_json, cfg.image_root, task=cfg.task)
item = data[0]
model = SGRMeme(cfg).to(cfg.device).eval()
with torch.inference_mode():
    logits, extra = model(
        [item["text"]], [item["image_path"]], [item["semantic_struct"]]
    )
print(logits.shape, extra["route_used"].shape)
```

单条样本的 `logits` 形状为 `[1, 2]`（Task 1）或 `[1, 5]`（Task 2）。`route_used` 的形状为 `[1]`。示例只加载了 Chinese-CLIP 的预训练权重，其他模块随机初始化，输出仅用于检查接口。

## English

### Overview

SGR-Meme is a semantic graph-guided model for multimodal harmful meme detection. It uses Chinese-CLIP as its vision-language encoder and combines a graph neural network with attention to fuse text, images, and structured semantics for harmfulness and category classification.

This release includes the [model code](meme.py), [dataset loader](dataset.py), and [ToxiCN-MM access instructions](DATA/README.md). It does not include training scripts or trained SGR-Meme checkpoints.

### Architecture

1. Chinese-CLIP extracts the text and image CLS representations and projects both to 512 dimensions.
2. A two-layer, four-head GAT encodes the six semantic fields as six nodes per meme. Each modality combines its own CLS with the six nodes and applies two self-attention layers to obtain an enhanced CLS.
3. The router predicts one of four routes from the original text and image representations. Route 0 uses both original representations, route 1 enhances the image, route 2 enhances the text, and route 3 enhances both modalities.
4. The classifier concatenates the two selected representations as a 1,024-dimensional vector. The classifier outputs two scores for Task 1 and five for Task 2.

### Prepare the data and encoder

1. Follow the [dataset notes](DATA/README.md) to obtain ToxiCN-MM. Prepare the six semantic fields separately for each meme.
2. Run these commands from the repository root to install the dependencies and download [Chinese-CLIP ViT-B/16](model/README.md).

```bash
python -m pip install -r requirements.txt
git lfs install
git clone https://huggingface.co/OFA-Sys/chinese-clip-vit-base-patch16 model/chinese-clip-vit-base-patch16
```

### Forward pass

Set `test_json`, `image_root`, and `clip_path` in [config.py](config.py). This example reads the first sample and checks the shapes of the classification and routing outputs.

```python
import torch
from config import cfg
from dataset import MemeDataset
from meme import SGRMeme

cfg.task = "task1"  # "task2" for five classes
data = MemeDataset(cfg.test_json, cfg.image_root, task=cfg.task)
item = data[0]
model = SGRMeme(cfg).to(cfg.device).eval()
with torch.inference_mode():
    logits, extra = model(
        [item["text"]], [item["image_path"]], [item["semantic_struct"]]
    )
print(logits.shape, extra["route_used"].shape)
```

For one sample, `logits` has shape `[1, 2]` for Task 1 or `[1, 5]` for Task 2. The shape of `route_used` is `[1]`. Only Chinese-CLIP loads pretrained weights. The other modules start with random weights, so this example checks the interface only.
