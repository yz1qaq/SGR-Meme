# SGR-Meme
# SGR-Meme: 基于语义图引导的多模态有害 Meme 检测

## 项目简介

本项目实现了一个基于语义图引导的多模态有害 meme 检测模型（SGR-Meme），使用 Chinese-CLIP 作为基础视觉 - 语言编码器，结合图神经网络和注意力机制进行多模态融合和分类。

## 模型架构

SGR-Meme 包含以下核心模块：

### 1. GraphSemanticMediator (GSM) Attention Network
- 使用 Graph (GAT) 编码语义结构信息
- 三层 G多头注意力机制AT 结构，
- 将语义字段（图片主体、文本角色、核心概念等）组织为图结构

### 2. GraphGuidedSemanticInjection (GSI)
- 跨模态注意力机制，将语义信息注入到文本和图像特征中
- 门控机制控制信息流动
- 增强文本和图像表示的语义理解

### 3. SemanticDecisionRouter (SDR)
- 动态路由机制，根据文本和图像特征决定处理策略
- 4 类路由：无害、文本模态、图像模态、双模态

### 4. HarmfulMemeClassifier模态特征
- 多融合
- 输出二分类（有害/无害）或五分类（有害类型）结果



## 数据准备

### 下载数据集

从 ToxiCN_MM 数据集获取数据：
https://github.com/DUT-lujunyu/ToxiCN_MM


### 数据格式

每个样本包含：
- `text`: meme 文本
- `path`: 图像路径
- `label`: 二分类标签（0/1）
- `type`: 多分类标签（0-4）
- `text_modal`: 文本模态标识
- `image_modal`: 图像模态标识
- `semantic_struct`: 语义结构字典

## 模型配置

编辑 `config.py` 进行配置：

```python
# 任务选择
task = "task1"  # task1: 二分类，task2: 五分类

# 数据路径
train_json = "Data/train_struct.json"
test_json = "Data/test_struct.json"
image_root = "Data/meme"

# 模型路径
clip_path = "model/chinese-clip-vit-base-patch16"

# 超参数
batch_size = 8
lr = 2e-5
max_epochs = 20
```

## 模型使用

### 加载预训练模型

从 HuggingFace 下载 Chinese-CLIP 模型：

```bash
git lfs install
git clone https://huggingface.co/OFA-Sys/chinese-clip-vit-base-patch16 model/chinese-clip-vit-base-p
```


## 语义使用以下 6字段说明

模型 个语义字段构建语义图：

1. **图片主体**: 图像中的主要对象或人物
2. **文本角色**: 文本中涉及的角色信息
3. **核心概念**: meme 要表达的核心思想或概念
4. **场景**: 图像的背景场景
5. **图像描述**: 详细的图像内容描述
6. **文本描述**: 详细的文本内容描述

## 模型特点

- **多模态融合**: 有效融合文本、图像和语义结构信息
- **图神经网络**: 使用 GAT 编码语义字段间的关系
- **动态路由**: 根据输入自动选择处理策略
- **可解释性**: 语义结构提供模型决策的可解释性

## 实验结果

在 ToxiCN_MM 数据集上的实验结果请参考相关论文。

## 引用

如果使用本代码或数据集，请引用：

```bibtex
@inproceedings{toxicn_mm,
  title={ToxiCN\_MM: A Large-scale Chinese Multimodal Harmful Meme Dataset},
  author={...},
  booktitle={NeurIPS},
  year={2024}
}
```

## 相关链接

- 数据集：https://github.com/DUT-lujunyu/ToxiCN_MM
- Chinese-CLIP: https://github.com/OFA-Sys/Chinese-CLIP
- HuggingFace 模型：https://huggingface.co/OFA-Sys/chinese-clip-vit-base-patch16


