"""DINOv2 ViT-B/14 spatial expert for SegMAN maritime fusion."""
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

RUN = Path('outputs/segman_dino_recall_261129')
PRETRAIN = RUN / 'dinov2_vitb14_261129.pth'
EXPERT = RUN / 'expert_261129.pth'
ROOT = Path('data/LaRS_20261119')
PARENT = Path('outputs/segman_b_pixel_maritime_20261128/best_pixel_maritime_20261128.pth')
CFG = 'local_configs/segman/base/segman_b_pixel_maritime_20261128.py'


class PatchEmbed(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Conv2d(3, 768, 14, stride=14)


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(768, 2304)
        self.proj = nn.Linear(768, 768)

    def forward(self, x):
        b, n, _ = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, 12, 64).permute(2, 0, 3, 1, 4).unbind()
        x = F.scaled_dot_product_attention(q, k, v)
        return self.proj(x.transpose(1, 2).reshape(b, n, 768))


class Mlp(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(768, 3072)
        self.fc2 = nn.Linear(3072, 768)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class LayerScale(nn.Module):
    def __init__(self):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(768))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(768, eps=1e-6)
        self.norm2 = nn.LayerNorm(768, eps=1e-6)
        self.attn, self.mlp = Attention(), Mlp()
        self.ls1, self.ls2 = LayerScale(), LayerScale()

    def forward(self, x):
        x = x + self.ls1.gamma * self.attn(self.norm1(x))
        return x + self.ls2.gamma * self.mlp(self.norm2(x))


class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embed = PatchEmbed()
        self.cls_token = nn.Parameter(torch.zeros(1, 1, 768))
        self.mask_token = nn.Parameter(torch.zeros(1, 768))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1370, 768))
        self.blocks = nn.ModuleList(Block() for _ in range(12))
        self.norm = nn.LayerNorm(768, eps=1e-6)

    def forward(self, image):
        x = self.patch_embed.proj(image)
        b, _, h, w = x.shape
        pos = self.pos_embed[:, 1:].reshape(1, 37, 37, 768).permute(0, 3, 1, 2)
        pos = F.interpolate(pos, scale_factor=((h + .1) / 37, (w + .1) / 37),
                            mode='bicubic', align_corners=False)
        x = (x + pos.to(x.dtype)).flatten(2).transpose(1, 2)
        cls = (self.cls_token + self.pos_embed[:, :1]).to(x.dtype).expand(b, -1, -1)
        x = torch.cat([cls, x], 1)
        levels = []
        for i, block in enumerate(self.blocks):
            x = block(x)
            if i in (3, 7, 11):
                levels.append(self.norm(x)[:, 1:].transpose(1, 2).reshape(b, 768, h, w))
        return levels


def conv(inp, out, stride=1):
    return nn.Sequential(nn.Conv2d(inp, out, 3, stride, 1, bias=False),
                         nn.GroupNorm(8, out), nn.GELU())


class MaritimeExpert(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = Backbone()
        self.project = nn.ModuleList(nn.Conv2d(768, 64, 1) for _ in range(3))
        self.context = conv(192, 96)
        self.detail = nn.Sequential(conv(3, 32, 2), conv(32, 48, 2), conv(48, 48))
        self.fuse = nn.Sequential(conv(144, 80), conv(80, 64), nn.Conv2d(64, 4, 1))

    def forward(self, x):
        levels = self.backbone(x)
        ctx = self.context(torch.cat([p(a) for p, a in zip(self.project, levels)], 1))
        detail = self.detail(x)
        ctx = F.interpolate(ctx, detail.shape[-2:], mode='bilinear', align_corners=False)
        logits = self.fuse(torch.cat([ctx, detail], 1))
        return F.interpolate(logits.float(), x.shape[-2:], mode='bilinear', align_corners=False)

    def initialize(self):
        self.backbone.load_state_dict(torch.load(PRETRAIN, map_location='cpu', weights_only=True), strict=True)
        self.backbone.requires_grad_(False)
        self.backbone.blocks[-2:].requires_grad_(True)

    def tuned_state(self):
        return {n: p.detach().cpu() for n, p in self.named_parameters() if p.requires_grad}

    def load_tuned(self, path=EXPERT):
        self.initialize()
        state = torch.load(path, map_location='cpu', weights_only=True)
        if set(state) != {n for n, p in self.named_parameters() if p.requires_grad}:
            raise ValueError('Expert checkpoint is incompatible with this decoder')
        self.load_state_dict(state, strict=False)
        return self.eval()
