"""SGR-Meme with routed CLS/node self-attention.

model = SGRMeme(cfg).to(cfg.device)
logits, extra = model(texts, image_paths, semantic_structs)
"""
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GATConv
from transformers import ChineseCLIPModel, ChineseCLIPProcessor


FIELD_NAMES = ["图片主体", "文本角色", "文本描述", "场景", "图像描述", "核心概念"]


class FieldGraph(nn.Module):
    """Two residual GAT layers over disjoint copies of the six-field graph."""

    def __init__(self, dim, heads):
        super().__init__()
        pairs = [(0, 3), (0, 4), (4, 5), (1, 5), (2, 5)]
        # GATConv adds the six self-loops itself.
        self.register_buffer("edges", torch.tensor(pairs + [(j, i) for i, j in pairs]).T.contiguous())
        self.layers = nn.ModuleList(GATConv(dim, dim, heads=heads, concat=False, dropout=0.1)
                                    for _ in range(2))
        self.norms = nn.ModuleList(nn.LayerNorm(dim) for _ in self.layers)
        self.dropout = nn.Dropout(0.1)

    def forward(self, fields):
        batch, count, dim = fields.shape
        offsets = torch.arange(batch, device=fields.device) * count
        edges = (self.edges[:, None, :] + offsets[None, :, None]).reshape(2, -1)
        x = fields.reshape(-1, dim)
        for layer, norm in zip(self.layers, self.norms):
            x = norm(x + self.dropout(F.elu(layer(x, edges))))
        return x.reshape(batch, count, dim)


class ModalityFusion(nn.Module):
    """Two post-norm Transformer layers; only the final CLS output is consumed."""

    def __init__(self, dim):
        super().__init__()
        self.first = nn.TransformerEncoderLayer(dim, 4, 4 * dim, dropout=0.1, batch_first=True)
        self.last = nn.TransformerEncoderLayer(dim, 4, 4 * dim, dropout=0.1, batch_first=True)

    def forward(self, tokens, nodes, token_padding=None, diagnostics=False):
        seq = torch.cat((tokens, nodes), dim=1)
        padding = None
        if token_padding is not None:
            node_padding = token_padding.new_zeros(nodes.shape[:2])
            padding = torch.cat((token_padding, node_padding), dim=1)
        seq = self.first(seq, src_key_padding_mask=padding)

        # Every position already interacted in layer one. In the final layer,
        # computing only the first query yields the CLS row of full self-attention.
        cls = seq[:, :1]
        layer = self.last
        update, weights = layer.self_attn(cls, seq, seq, key_padding_mask=padding,
                                          need_weights=diagnostics)
        cls = layer.norm1(cls + layer.dropout1(update))
        update = layer.linear2(layer.dropout(layer.activation(layer.linear1(cls))))
        cls = layer.norm2(cls + layer.dropout2(update))
        # Head-averaged CLS attention on the six fields. The remaining mass
        # belongs to the modality positions; field weights are not renormalized.
        field_weights = weights[:, 0, -nodes.size(1):] if diagnostics else None
        return cls[:, 0], field_weights


class SGRMeme(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        dim = cfg.hidden_dim
        self.processor = ChineseCLIPProcessor.from_pretrained(cfg.clip_path)
        self.clip = ChineseCLIPModel.from_pretrained(cfg.clip_path)
        if self.clip.config.projection_dim != dim or dim % 4:
            raise ValueError("hidden_dim must match the CLIP projection size and be divisible by four")
        if cfg.freeze_clip:
            self.clip.requires_grad_(False)
        self.graph = FieldGraph(dim, cfg.gat_heads)
        self.text_fusion = ModalityFusion(dim)
        self.image_fusion = ModalityFusion(dim)
        self.router = nn.Sequential(nn.Linear(2 * dim, 256), nn.LayerNorm(256), nn.ReLU(), nn.Dropout(0.1),
                                    nn.Linear(256, 256), nn.LayerNorm(256), nn.ReLU(), nn.Dropout(0.1),
                                    nn.Linear(256, 4))
        self.classifier = nn.Sequential(nn.Linear(2 * dim, 256), nn.LayerNorm(256), nn.ReLU(),
                                        nn.Dropout(0.1), nn.Linear(256, cfg.num_classes))

    def _text(self, texts):
        batch = self.processor(text=texts, padding=True, truncation=True, max_length=64,
                               return_tensors="pt").to(self.graph.edges.device)
        mask = batch["attention_mask"]
        hidden = self.clip.text_model(input_ids=batch["input_ids"], attention_mask=mask).last_hidden_state
        return self.clip.text_projection(hidden[:, :1]), ~mask[:, :1].bool()

    def _images(self, paths):
        images = []
        for path in paths:
            with Image.open(path) as image:
                images.append(image.convert("RGB"))
        batch = self.processor(images=images, return_tensors="pt").to(self.graph.edges.device)
        hidden = self.clip.vision_model(**batch).last_hidden_state
        return self.clip.visual_projection(hidden[:, :1])

    def _nodes(self, structs):
        fields = [row.get(key) or f"{key}：无描述" for row in structs for key in FIELD_NAMES]
        encoded, _ = self._text(fields)
        return self.graph(encoded.reshape(len(structs), len(FIELD_NAMES), -1))

    def forward(self, texts, image_paths, semantic_structs, route_label=None,
                use_pred_route=True, diagnostics=False):
        if diagnostics and self.training:
            raise ValueError("Use eval() for route diagnostics")
        if not len(texts) or len(texts) != len(image_paths) or len(texts) != len(semantic_structs):
            raise ValueError("Expected equally sized nonempty text, image and field batches")
        text, padding = self._text(texts)
        image = self._images(image_paths)
        t, i = text[:, 0], image[:, 0]
        route_logits = self.router(torch.cat((t, i), dim=-1))
        route = route_logits.argmax(-1)
        if not use_pred_route and route_label is not None:
            route = torch.as_tensor(route_label, device=t.device)
            if route.shape != (len(texts),) or route.dtype != torch.long or ((route < 0) | (route > 3)).any():
                raise ValueError("Expected one integer route (0..3) per sample")
        elif getattr(self.cfg, "routing_variant", "learned") in ("fixed_aux", "fixed_plain"):
            route = torch.full_like(route, 3)

        nodes = self._nodes(semantic_structs)
        t_new, wt = self.text_fusion(text, nodes, padding, diagnostics)
        i_new, wi = self.image_fusion(image, nodes, diagnostics=diagnostics)
        t_final = torch.where((route >= 2)[:, None], t_new, t)
        i_final = torch.where((route % 2 == 1)[:, None], i_new, i)
        logits = self.classifier(torch.cat((t_final, i_final), dim=-1))
        extra = {"route_logits": route_logits, "route_used": route}
        if diagnostics:
            pairs = [(t, i), (t, i_new), (t_new, i), (t_new, i_new)]
            extra["candidate_logits"] = torch.stack(
                [self.classifier(torch.cat(pair, dim=-1)) for pair in pairs], dim=1)
            extra["field_attention"] = torch.stack((wt, wi), dim=1)
        return logits, extra
