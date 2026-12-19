# ToxiCN-MM

## 数据获取 / Dataset access

- [原作者仓库 / Official repository](https://github.com/DUT-lujunyu/ToxiCN_MM)
- [公开标注 / Public annotations](https://github.com/DUT-lujunyu/ToxiCN_MM/tree/main/data)
- [完整数据申请表 / Full dataset request form](https://forms.gle/UN61ZNfTgMZKfMrv7)

请按原作者的说明申请完整数据，并遵守其使用条件。本仓库不镜像原始图像。SGR-Meme 的六个语义字段需另行准备，字段生成方法见论文补充材料。

Follow the authors’ instructions to request the complete dataset and observe their terms of use. This repository does not mirror the original images. Prepare the six SGR-Meme fields separately as described in the supplementary material.

## 输入格式 / Input format

[数据加载器 / MemeDataset](../dataset.py) 读取 UTF-8 JSON 数组。`path` 相对于 `image_root`。默认路径见 [config.py](../config.py)。

The loader reads a UTF-8 JSON array. Each image path is relative to `image_root`. See [config.py](../config.py) for the default paths.

| Key | 中文 | English |
| --- | --- | --- |
| `text` | 梗图文字转录 | Meme text |
| `path` | 图像相对路径 | Relative image path |
| `label` | 整体有害性，0 或 1 | Binary harmfulness label for Task 1 |
| `type` | 五分类标签，0 至 4 | Class label for Task 2 (0–4) |
| `text_modal` | 文本有害性标注，0 或 1 | Text harmfulness annotation (0 or 1) |
| `image_modal` | 图像有害性标注，0 或 1 | Image harmfulness annotation (0 or 1) |
| `semantic_struct` | 六个生成字段组成的字典 | Dictionary of six generated descriptions |

保留以下中文键名。模型按键名读取字段。若未提供 `semantic_struct` 字典，加载器将读取同名顶层字段。

Keep the Chinese keys below. The model looks up each field by name. If `semantic_struct` is absent, the loader reads the same keys from the top level of the sample.

| Key | Meaning |
| --- | --- |
| `图片主体` | Image subject |
| `文本角色` | Text role |
| `文本描述` | Text description |
| `场景` | Scene |
| `图像描述` | Image description |
| `核心概念` | Core concept |
