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

## 项目结构

```
SGR-Meme/
├── meme.py              # 主模型定义
├── config.py            # 配置文件
├── dataset.py           # 数据集加载
├── model/               # 预训练模型目录
│   └── README.md        # Chinese-CLIP 模型说明
├── DATA/                # 数据目录
│   ├── meme/            # 图像文件
│   ├── train_struct.json
│   ├── test_struct.json
│   └── README.md        # 数据集说明
└── README.md            # 项目说明文件
```

## 环境要求

- Python 3.8+
- PyTorch 1.9+
- transformers
- torch-geometric
- Pillow

### 安装依赖

```bash
pip install torch torchvision
pip install transformers
pip install torch-geometric
pip install Pillow
```

## 数据准备

### 1. 下载数据集

从 ToxiCN_MM 数据集获取数据：
https://github.com/DUT-lujunyu/ToxiCN_MM

### 2. 目录结构

将数据按照以下结构组织：

```
DATA/
├── meme/              # 所有 meme 图像文件
├── train_struct.json  # 训练集（包含语义结构标注）
└── test_struct.json   # 测试集（包含语义结构标注）
```

### 3. 数据格式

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

### atch16推理示例

```python
import torch
from meme import SGRMeme
from config import cfg

# 加载模型
model = SGRMeme(cfg).to(cfg.device)
model.load_state_dict(torch.load("outputs/best_model.pt"))
model.eval()

# 推理
texts = ["示例文本"]
image_paths = ["Data/meme/example.jpg"]
semantic_structs = [{
    "图片主体": "主体描述",
    "文本角色": "角色描述",
    "核心概念": "概念描述",
    "场景": "场景描述",
    "图像描述": "图像详细描述",
    "文本描述": "文本详细描述"
}]

with torch.no_grad():
    logits, aux = model(texts, image_paths, semantic_structs)
    prediction = logits.argmax(dim=-1)
    print(f"预测结果：{prediction.item()}")
```

### 训练示例

```python
from torch.utils.data import DataLoader
from dataset import MemeDataset
from meme import SGRMeme
from config import cfg

# 加载数据
train_dataset = MemeDataset(cfg.train_json, cfg.image_root, cfg.task)
train_loader = DataLoader(train_dataset, batch_size=cfg.batch_size, shuffle=True)

# 初始化模型
model = SGRMeme(cfg).to(cfg.device)
optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

#
for epoch in range 训练循环(cfg.max_epochs):
    model.train()
    for batch in train_loader:
        texts = batch["text"]
        image_paths = batch["image_path"]
        semantic_structs = batch["semantic_struct"]
        labels = batch["label"].to(cfg.device)
        route_labels = batch["route_label"].to(cfg.device)
        
        optimizer.zero_grad()
        logits, aux = model(texts, image_paths, semantic_structs, route_labels)
        
        # 计算损失
        loss = F.cross_entropy(logits, labels)
        if cfg.use_router:
            route_loss = F.cross_entropy(aux["route_logits"], route_labels)
            loss += cfg.router_loss_weight * route_loss
        
        loss.backward()
        optimizer.step()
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

## License

本项目仅供学术研究和教育使用。

## 联系方式

如有问题，请通过 GitHub Issues 联系。
