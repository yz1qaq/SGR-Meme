# Chinese-CLIP-ViT-Base-Patch16 模型

## 模型来源

本模型使用 Opendatalab 提供的 Chinese-CLIP 预训练模型。

## 下载方式

从 HuggingFace 下载：
```bash
git lfs install
git clone https://huggingface.co/OFA-Sys/chinese-clip-vit-base-patch16
```

或者使用 transformers 直接加载：
```python
from transformers import ChineseCLIPProcessor, ChineseCLIPModel

processor = ChineseCLIPProcessor.from_pretrained("OFA-Sys/chinese-clip-vit-base-patch16")
model = ChineseCLIPModel.from_pretrained("OFA-Sys/chinese-clip-vit-base-patch16")
```

## 模型说明

- **模型架构**: CLIP (Contrastive Language-Image Pre-training)
- **Backbone**: ViT-B/16
- **隐藏层维度**: 512
- **训练数据**: 大规模中文图文对数据

## 使用方法

在本项目中，模型路径配置在 `config.py` 中：
```python
clip_path = os.path.join(base_dir, "model/chinese-clip-vit-base-patch16")
```

请确保将下载的模型文件放置在 `model/chinese-clip-vit-base-patch16` 目录下。

## 参考文献

- Chinese-CLIP: https://github.com/OFA-Sys/Chinese-CLIP
- CLIP 论文: https://arxiv.org/abs/2103.00020
