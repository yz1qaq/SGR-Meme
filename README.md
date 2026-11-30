# SGR-Meme

[中文](#中文) · [English](#english)

## 中文

### 项目简介

SGR-Meme 是一个基于语义图引导的多模态有害 Meme 检测模型。它使用 Chinese-CLIP 作为视觉与语言编码器，结合图神经网络和注意力机制，融合文本、图像和结构化语义信息，判断 Meme 是否有害及其类别。

### 模型架构

1. **语义图中介 `GraphSemanticMediator`（GSM）**。将图片主体、文本角色、核心概念等六个字段组织为语义图，用多头图注意力网络（GAT）编码字段间的关系，并通过全局均值池化得到图表示。当前实现声明了三层 GAT，前向传播使用前两层，默认使用 4 个注意力头。
2. **图引导语义注入 `GraphGuidedSemanticInjection`（GSI）**。通过交叉注意力将语义图信息注入文本和图像特征，用门控机制调节注入量，增强两种模态的语义表示。
3. **语义决策路由 `SemanticDecisionRouter`（SDR）**。根据文本和图像特征进行动态路由。四种策略对应无害、文本模态、图像模态和双模态，决定哪些模态使用语义增强后的表示。
4. **有害 Meme 分类器 `HarmfulMemeClassifier`**。融合文本、图像及语义图特征，并结合文本和图像特征的逐元素乘积及绝对差，输出二分类（有害或无害）或五分类（有害类型任务）结果。

六个语义字段及其关系使输入分类器的结构化语义信息可查阅。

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

在 `config.py` 中设置任务、路径和超参数。下方列出默认值，相对路径以仓库根目录为基准。

```python
# 任务
task = "task1"  # task1 为二分类，task2 为五分类

# 数据路径
train_json = "Data/train_struct.json"
test_json = "Data/test_struct.json"
image_root = "Data/meme"

# 预训练模型路径
clip_path = "model/chinese-clip-vit-base-patch16"

# 超参数
batch_size = 8
lr = 2e-5
max_epochs = 20
```

### 加载预训练模型

在仓库根目录执行以下命令。从 Hugging Face 下载 Chinese-CLIP ViT-B/16 后，将目录改为 `clip_path` 中的默认名称。更多加载方式见 [预训练模型说明](model/README.md)。

```bash
git lfs install
git clone https://huggingface.co/OFA-Sys/chinese-clip-vit-base-patch16 model/chinese-clip-vit-base-p
mv model/chinese-clip-vit-base-p model/chinese-clip-vit-base-patch16
```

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

1. **`GraphSemanticMediator` (GSM)** builds a semantic graph from six fields, including the main image subject, text roles, and core concept. A multi-head graph attention network (GAT) encodes the relationships between fields, and global mean pooling produces the graph representation. The current implementation declares three GAT layers and uses the first two in the forward pass. It defaults to four attention heads.
2. **`GraphGuidedSemanticInjection` (GSI)** uses cross-attention to inject semantic graph information into the text and image features. Gates regulate the amount of information added to each modality.
3. **`SemanticDecisionRouter` (SDR)** dynamically selects from four routing strategies based on the text and image features. The strategies correspond to harmless, text, image, and both modalities. The selected strategy determines which modalities use semantically enhanced representations.
4. **`HarmfulMemeClassifier`** fuses text, image, and semantic graph features alongside the element-wise product and absolute difference of the text and image features. It produces logits for binary classification (harmful or harmless) or the five-class harmfulness category task.

The six semantic fields and their relationships make the structured semantic input to the classifier inspectable.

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

Set the task, paths, and hyperparameters in `config.py`. The defaults are shown below, with relative paths resolved from the repository root.

```python
# Task
task = "task1"  # task1 for binary classification, task2 for five-class classification

# Data paths
train_json = "Data/train_struct.json"
test_json = "Data/test_struct.json"
image_root = "Data/meme"

# Pretrained model path
clip_path = "model/chinese-clip-vit-base-patch16"

# Hyperparameters
batch_size = 8
lr = 2e-5
max_epochs = 20
```

### Load the pretrained model

Run these commands from the repository root. After downloading Chinese-CLIP ViT-B/16 from Hugging Face, rename its directory to match the default `clip_path`. See the [pretrained model notes](model/README.md) for more loading options.

```bash
git lfs install
git clone https://huggingface.co/OFA-Sys/chinese-clip-vit-base-patch16 model/chinese-clip-vit-base-p
mv model/chinese-clip-vit-base-p model/chinese-clip-vit-base-patch16
```

### Experimental results

See the project paper for experimental results on ToxiCN_MM.

### Related links

- [ToxiCN_MM dataset](https://github.com/DUT-lujunyu/ToxiCN_MM)
- [Chinese-CLIP source code](https://github.com/OFA-Sys/Chinese-CLIP)
- [Chinese-CLIP ViT-B/16 on Hugging Face](https://huggingface.co/OFA-Sys/chinese-clip-vit-base-patch16)
