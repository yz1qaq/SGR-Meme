# SGR-Meme

[中文](#中文) · [English](#english)

## 中文

### 项目简介

SGR-Meme 是一个基于语义图引导的多模态有害 Meme 检测模型。它使用 Chinese-CLIP 作为视觉与语言编码器，结合图神经网络和注意力机制，融合文本、图像和结构化语义信息，判断 Meme 是否有害及其类别。

### 模型架构

1. Chinese-CLIP 提取文本和图像各自的 CLS 表示，并投影到 512 维。
2. 两层四头 GAT 将每条样本的六个语义字段编码成六个节点。文本和图像各自将 CLS 与这六个节点组成七个 token，并通过两层自注意力得到增强后的 CLS。
3. 路由头根据原始图文表示预测四条路线。路线 0 使用原始图文，路线 1 只增强图像，路线 2 只增强文本，路线 3 同时增强图文。
4. 分类器拼接两个选中的向量，输入维度是 1024。Task1 和 Task2 分别训练，输出分别为 2 类和 5 类。

### 数据准备

按 ToxiCN_MM 仓库的说明申请并下载数据，参见本仓库的 [数据说明](DATA/README.md)。按下方配置准备训练和测试 JSON，并将图像放入 `image_root` 指定的目录。默认运行路径以 `Data/` 开头，仓库中的数据说明位于 `DATA/`。在区分大小写的文件系统上，请使用与配置一致的目录名。[ToxiCN_MM 数据集](https://github.com/DUT-lujunyu/ToxiCN_MM)

| 样本字段 | 含义 |
| --- | --- |
| `text` | Meme 文本 |
| `path` | 图像路径，数据加载器将其与 `image_root` 拼接 |
| `label` | 二分类标签（`0` 或 `1`） |
| `type` | 五分类标签（`0`–`4`） |
| `text_modal` | 文本模态标识 |
| `image_modal` | 图像模态标识 |
| `semantic_struct` | 语义结构字典。如果未提供字典，数据加载器从样本的同名顶层字段读取语义信息。 |

### 语义图字段

JSON 中请保留以下中文键名。

| 字段 | 含义 |
| --- | --- |
| `图片主体` | 图像中的主要对象或人物 |
| `文本角色` | 文本中涉及的角色 |
| `核心概念` | Meme 表达的核心思想或概念 |
| `场景` | 图像的背景场景 |
| `图像描述` | 对图像内容的详细描述 |
| `文本描述` | 对文本内容的详细描述 |

### 模型配置

在 `config.py` 中配置训练和测试 JSON、图像目录与 Chinese-CLIP 路径。
`train.py` 默认使用官方划分，训练 20 个 epoch 后保存最后一轮权重并评估。
训练入口支持 `--seed` 和 `--batch-size`。也可通过 `CLIP_PATH` 指定本地权重目录。

### 加载预训练模型

在仓库根目录执行以下命令。从 Hugging Face 下载 Chinese-CLIP ViT-B/16 到 `clip_path` 中的默认目录。更多加载方式见 [预训练模型说明](model/README.md)。

```bash
git lfs install
git clone https://huggingface.co/OFA-Sys/chinese-clip-vit-base-patch16 model/chinese-clip-vit-base-patch16
```

### 单卡训练

`train.py` 要求仅有一张可见的 CUDA GPU。以下示例使用官方数据划分，每条命令用一个随机种子训练一个任务。论文第 V 节给出了多卡实验的配置，其中的批量大小按每张 GPU 计算。

可根据显存使用 `--batch-size` 调整单卡批量大小。若省略该参数，脚本会读取环境变量 `BATCH_SIZE`，未设置时默认为 16。

```bash
python -m pip install -r requirements.txt
CUDA_VISIBLE_DEVICES=0 python -u train.py task1 --split official --seed 42
CUDA_VISIBLE_DEVICES=0 python -u train.py task2 --split official --seed 42
```

每个任务和种子都有独立的结果目录。训练脚本保存最后一轮权重、逐样本预测、候选路线 logits 和评估指标。模型入口为 `from meme import SGRMeme`。

### 实验结果

ToxiCN_MM 数据集上的实验结果请参考项目相关论文。

### 相关链接

- [ToxiCN_MM 数据集](https://github.com/DUT-lujunyu/ToxiCN_MM)
- [Chinese-CLIP 源码](https://github.com/OFA-Sys/Chinese-CLIP)
- [Hugging Face 上的 Chinese-CLIP ViT-B/16](https://huggingface.co/OFA-Sys/chinese-clip-vit-base-patch16)

## English

### Overview

SGR-Meme is a semantic graph-guided model for multimodal harmful meme detection. It uses Chinese-CLIP as its vision-language encoder and combines a graph neural network with attention to fuse text, images, and structured semantics for harmfulness and category classification.

### Architecture

1. Chinese-CLIP extracts the text and image CLS representations and projects both to 512 dimensions.
2. A two-layer, four-head GAT encodes the six semantic fields as six nodes per meme. Each modality combines its own CLS with the six nodes and applies two self-attention layers to obtain an enhanced CLS.
3. The router predicts one of four routes from the original text and image representations. Route 0 uses both original representations, route 1 enhances the image, route 2 enhances the text, and route 3 enhances both modalities.
4. The classifier concatenates the two selected representations as a 1,024-dimensional vector. Task1 and Task2 are trained separately and have two and five output classes, respectively.

### Data preparation

Follow the ToxiCN_MM repository's instructions to request and download the dataset. See this repository's [dataset notes](DATA/README.md). Prepare the training and test JSON files at the configured paths and place images under `image_root`. The default runtime paths start with `Data/`, and the dataset notes live under `DATA/`. On a case-sensitive file system, use the directory name specified in your configuration. [ToxiCN_MM dataset](https://github.com/DUT-lujunyu/ToxiCN_MM)

| Sample field | Meaning |
| --- | --- |
| `text` | Meme text |
| `path` | Image path, joined with `image_root` by the data loader |
| `label` | Binary label (`0` or `1`) |
| `type` | Five-class label (`0`–`4`) |
| `text_modal` | Text modality indicator |
| `image_modal` | Image modality indicator |
| `semantic_struct` | Dictionary of semantic fields. If a dictionary is absent, the data loader reads the semantic fields from the sample's top level. |

### Semantic graph fields

Use the original Chinese keys in the JSON.

| Field | Meaning |
| --- | --- |
| `图片主体` | Main object or person in the image |
| `文本角色` | Roles or characters mentioned in the text |
| `核心概念` | Central idea or concept conveyed by the meme |
| `场景` | Background setting of the image |
| `图像描述` | Detailed description of the image content |
| `文本描述` | Detailed description of the text content |

### Configuration

Set the train and test JSON paths, image directory, and Chinese-CLIP path in `config.py`.
By default, `train.py` uses the official split, trains for 20 epochs, and evaluates the final checkpoint.
Use `--seed` and `--batch-size` to configure the run. Set `CLIP_PATH` to use a different local checkpoint.

### Load the pretrained model

Run these commands from the repository root. Download Chinese-CLIP ViT-B/16 from Hugging Face into the default `clip_path` directory. See the [pretrained model notes](model/README.md) for more loading options.

```bash
git lfs install
git clone https://huggingface.co/OFA-Sys/chinese-clip-vit-base-patch16 model/chinese-clip-vit-base-patch16
```

### Single-GPU training

`train.py` runs one task with one seed and requires exactly one visible CUDA GPU. The examples below use the official split on a single GPU. Section V of the paper reports the multi-GPU training configuration and gives batch sizes per GPU.

Use `--batch-size` to adjust the batch size to fit GPU memory. If you omit this option, the script reads `BATCH_SIZE` from the environment and defaults to 16 if the variable is unset.

```bash
python -m pip install -r requirements.txt
CUDA_VISIBLE_DEVICES=0 python -u train.py task1 --split official --seed 42
CUDA_VISIBLE_DEVICES=0 python -u train.py task2 --split official --seed 42
```

Each task and seed produces a separate run directory with the final weights, per-example predictions, candidate-route logits, and evaluation metrics. Import the model with `from meme import SGRMeme`.

### Experimental results

See the project paper for experimental results on ToxiCN_MM.

### Related links

- [ToxiCN_MM dataset](https://github.com/DUT-lujunyu/ToxiCN_MM)
- [Chinese-CLIP source code](https://github.com/OFA-Sys/Chinese-CLIP)
- [Chinese-CLIP ViT-B/16 on Hugging Face](https://huggingface.co/OFA-Sys/chinese-clip-vit-base-patch16)
