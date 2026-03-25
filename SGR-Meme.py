
import os
import sys
import json
from typing import List, Dict, Optional

from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers import ChineseCLIPProcessor, ChineseCLIPModel
from torch_geometric.data import Data, Batch as GeoBatch
from torch_geometric.nn import GATConv, global_mean_pool

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
sys.path.append(PARENT_DIR)

from config import cfg

class CrossAttention(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.scale = dim ** -0.5
        self.Wq = nn.Linear(dim, dim)
        self.Wk = nn.Linear(dim, dim)
        self.Wv = nn.Linear(dim, dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, q, k, v):
        Q = self.Wq(q)
        K = self.Wk(k)
        V = self.Wv(v)

        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale

        attn_weights = F.softmax(attn_scores, dim=-1)

        out = torch.matmul(attn_weights, V)

        return self.proj(out)

FIELD_NAMES = ["图片主体","文本角色","文本描述","场景","图像描述","核心概念"]

def build_edge_index():
    idx = {k: i for i, k in enumerate(FIELD_NAMES)}

    edges = [
        (idx["图片主体"], idx["场景"]),
        (idx["图片主体"], idx["图像描述"]),
        (idx["图像描述"], idx["核心概念"]),
        (idx["文本角色"], idx["核心概念"]),
        (idx["文本描述"], idx["核心概念"]),
    ]

    edges = edges + [(j, i) for i, j in edges]

    for i in range(len(FIELD_NAMES)):
        edges.append((i, i))

    return torch.tensor(edges, dtype=torch.long).t().contiguous()

class SemanticGraphEncoder(nn.Module):
    def __init__(self, dim=512, heads=4, dropout=0.1):
        super().__init__()
        self.gat1 = GATConv(dim, dim, heads=heads, concat=False, dropout=dropout)
        self.gat2 = GATConv(dim, dim, heads=heads, concat=False, dropout=dropout)
        self.gat3 = GATConv(dim, dim, heads=heads, concat=False, dropout=dropout)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.norm3 = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, data: Data):
        x = data.x
        x = self.norm1(x + self.dropout(F.elu(self.gat1(x, data.edge_index))))
        x = self.norm2(x + self.dropout(F.elu(self.gat2(x, data.edge_index))))
        return global_mean_pool(x, data.batch)

class GraphSemanticMediator(nn.Module):
    def __init__(self, clip, processor, dim, heads, device):
        super().__init__()
        self.clip = clip
        self.processor = processor
        self.device = device
        self.graph = SemanticGraphEncoder(dim, heads)
        self.register_buffer("edge_index", build_edge_index())
        self.num_nodes = len(FIELD_NAMES)

    def forward(self, semantic_structs: List[Dict], freeze_clip: bool):
        batch_size = len(semantic_structs)

        texts = []
        for sem in semantic_structs:
            for k in FIELD_NAMES:
                t = sem.get(k, "")
                texts.append(t if t else f"{k}：无描述")

        batch = self.processor(
            text=texts,
            padding=True,
            truncation=True,
            max_length=64,
            return_tensors="pt",
        ).to(self.device)

        def encode():
            out = self.clip.text_model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                return_dict=True,
            )
            cls = out.last_hidden_state[:, 0, :]
            return self.clip.text_projection(cls)

        with torch.no_grad() if freeze_clip else torch.enable_grad():
            node_x = encode()

        batch_idx = torch.arange(batch_size, device=self.device).repeat_interleave(self.num_nodes)
        edge_index_batch = torch.cat([
            self.edge_index + i * self.num_nodes
            for i in range(batch_size)
        ], dim=1)

        data = Data(
            x=node_x,
            edge_index=edge_index_batch,
            batch=batch_idx
        ).to(self.device)

        return self.graph(data)

class SemanticDecisionRouter(nn.Module):
    def __init__(self, dim, hidden_dim=256, dropout=0.1):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(hidden_dim, 4),
        )

    def forward(self, t, i):
        combined = torch.cat([t, i], dim=-1)
        return self.net(combined)

class GraphGuidedSemanticInjection(nn.Module):
    def __init__(self, dim, dropout=0.1):
        super().__init__()
        self.att_t = CrossAttention(dim)
        self.att_i = CrossAttention(dim)

        self.gate_t = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.Sigmoid()
        )
        self.gate_i = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.Sigmoid()
        )

        self.cross_modal = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        self.norm_t = nn.LayerNorm(dim)
        self.norm_i = nn.LayerNorm(dim)

    def forward(self, t, i, s):
        t_enhanced = self.att_t(t, s, s)
        i_enhanced = self.att_i(i, s, s)

        gate_t = self.gate_t(torch.cat([t, s], dim=-1))
        gate_i = self.gate_i(torch.cat([i, s], dim=-1))

        t_gated = t + gate_t * t_enhanced
        i_gated = i + gate_i * i_enhanced

        cross_info = self.cross_modal(torch.cat([t_gated, i_gated], dim=-1))

        t_out = self.norm_t(t_gated + 0.1 * cross_info)
        i_out = self.norm_i(i_gated + 0.1 * cross_info)

        return t_out, i_out

class HarmfulMemeClassifier(nn.Module):
    def __init__(self, dim, n, hidden_dim=256, dropout=0.1):
        super().__init__()

        self.concat_proj = nn.Linear(dim * 3, hidden_dim)
        self.mul_proj = nn.Linear(dim, hidden_dim)
        self.diff_proj = nn.Linear(dim, hidden_dim)

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(hidden_dim, n),
        )

    def forward(self, t, i,s):
        concat = self.concat_proj(torch.cat([t, i,s], dim=-1))
        mul = self.mul_proj(t * i)
        diff = self.diff_proj(torch.abs(t - i))

        fused = torch.cat([concat, mul, diff], dim=-1)
        return self.classifier(fused)

class SGRMeme(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.device = torch.device(cfg.device)

        self.processor = ChineseCLIPProcessor.from_pretrained(cfg.clip_path)
        self.clip = ChineseCLIPModel.from_pretrained(cfg.clip_path).to(self.device)

        if cfg.freeze_clip:
            for p in self.clip.parameters():
                p.requires_grad = False

        self.GSM = GraphSemanticMediator(
            self.clip, self.processor, cfg.hidden_dim, cfg.gat_heads, self.device
        )

        self.GSI = GraphGuidedSemanticInjection(cfg.hidden_dim)
        self.router = SemanticDecisionRouter(cfg.hidden_dim)
        self.cls = HarmfulMemeClassifier(cfg.hidden_dim, cfg.num_classes)

    def encode_text(self, texts):
        batch = self.processor(
            text=texts,
            padding=True,
            truncation=True,
            max_length=64,
            return_tensors="pt",
        ).to(self.device)

        out = self.clip.text_model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            return_dict=True,
        )
        cls = out.last_hidden_state[:, 0, :]
        return self.clip.text_projection(cls)

    def encode_image(self, paths):
        imgs = [Image.open(p).convert("RGB") for p in paths]
        batch = self.processor(images=imgs, return_tensors="pt").to(self.device)
        return self.clip.vision_model(**batch).last_hidden_state[:, 0, :] @ self.clip.visual_projection.weight.T

    def forward(self, texts, image_paths, semantic_structs, route_label=None, use_pred_route=True):
        txt = self.encode_text(texts)
        img = self.encode_image(image_paths)
        sem = self.GSM(semantic_structs, freeze_clip=self.cfg.freeze_clip)

        route_logits = self.router(txt, img)
        route = route_logits.argmax(-1) if use_pred_route or route_label is None else route_label.to(self.device)

        txt_e, img_e = self.GSI(txt, img, sem)

        txt_f = torch.where((route >= 2).unsqueeze(-1), txt_e, txt)
        img_f = torch.where((route % 2 == 1).unsqueeze(-1), img_e, img)

        logits = self.cls(txt_f, img_f,sem)


        return logits, {
            "route_logits": route_logits,
            "route_used": route,
        }
