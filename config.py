import os
import torch


class Config:
    base_dir = os.path.dirname(os.path.abspath(__file__))

    task = "task1"

    train_json = os.path.join(base_dir, "Data/train_struct.json")
    test_json = os.path.join(base_dir, "Data/test_struct.json")
    image_root = os.path.join(base_dir, "Data/meme")

    clip_path = os.path.join(base_dir, "model/chinese-clip-vit-base-patch16")

    hidden_dim = 512
    gat_heads = 4
    freeze_clip = False
    device = "cuda" if torch.cuda.is_available() else "cpu"

    @property
    def num_classes(self):
        return 2 if self.task == "task1" else 5

    def update(self, **kwargs):
        for k, v in kwargs.items():
            if hasattr(self, k):
                setattr(self, k, v)
            else:
                print(f"[Config] Warning: invalid key = {k}")

    def print_config(self):
        print("=" * 60)
        print("Current Config:")
        print("=" * 60)
        for k in dir(self):
            if k.startswith("_"):
                continue
            v = getattr(self, k)
            if callable(v):
                continue
            print(f"{k:28s}: {v}")
        print("=" * 60)


cfg = Config()

if __name__ == "__main__":
    cfg.print_config()
