# Chinese-CLIP ViT-B/16

SGR-Meme 使用 [OFA-Sys 的 Chinese-CLIP ViT-B/16](https://huggingface.co/OFA-Sys/chinese-clip-vit-base-patch16)。文本和图像编码器的隐藏维度均为 768。两个模态的 CLS 表示分别投影到 512 维。

SGR-Meme uses [Chinese-CLIP ViT-B/16](https://github.com/OFA-Sys/Chinese-CLIP) from OFA-Sys. Both encoders have a hidden size of 768. Each modality’s CLS representation is projected to 512 dimensions.

## 下载 / Download

在仓库根目录执行以下命令。Run these commands from the repository root.

```bash
git lfs install
git clone https://huggingface.co/OFA-Sys/chinese-clip-vit-base-patch16 model/chinese-clip-vit-base-patch16
```

若已有本地权重，请将 [config.py](../config.py) 中的 `clip_path` 指向包含模型和处理器文件的目录。

If you already have a local copy, set `clip_path` in [config.py](../config.py) to the directory that contains the model and processor files.
