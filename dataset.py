import os
import json
from torch.utils.data import Dataset


FIELD_NAMES = [
    "图片主体",
    "文本角色",
    "核心概念",
    "场景",
    "图像描述",
    "文本描述",
]


def build_semantic_struct(item: dict) -> dict:
    if "semantic_struct" in item and isinstance(item["semantic_struct"], dict):
        return item["semantic_struct"]
    sem = {}
    for k in FIELD_NAMES:
        sem[k] = item.get(k, "")
    return sem


def build_route_label(label01: int, text_modal: int, image_modal: int) -> int:
    if int(label01) == 0:
        return 0
    tm, im = int(text_modal), int(image_modal)
    if tm == 1 and im == 1:
        return 0
    if tm == 1 and im == 0:
        return 1
    if tm == 0 and im == 1:
        return 2
    return 3


class MemeDataset(Dataset):
    def __init__(self, json_path, image_root, task="task1"):
        super().__init__()
        self.task = task
        self.image_root = image_root

        with open(json_path, "r", encoding="utf-8") as f:
            self.data = json.load(f)

        print(f"[MemeDataset] Loaded {len(self.data)} samples from {json_path}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]

        text = item["text"]
        img_path = os.path.join(self.image_root, item["path"])
        semantic_struct = build_semantic_struct(item)

        if self.task == "task1":
            main_label = int(item["label"])  # 0/1
        else:
            main_label = int(item["type"])   # 0..4

        label01 = int(item.get("label", 0))
        text_modal = int(item.get("text_modal", 0))
        image_modal = int(item.get("image_modal", 0))
        route_label = build_route_label(label01, text_modal, image_modal)

        sample = {
            "text": text,
            "image_path": img_path,
            "semantic_struct": semantic_struct,
            "label": main_label,
            "route_label": route_label,
        }
        return sample
