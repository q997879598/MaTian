"""Frozen DINOv2-L semantic features and a native-resolution residual mask decoder."""
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from dino_maritime_261129 import conv

RUN = Path('outputs/segman_native_detail_261129')
PRETRAIN = RUN/'dinov2_vitl14_261129.pth'
BEST = RUN/'best_native_261129.pth'


class Attention(nn.Module):
    def __init__(self, dim=1024):
        super().__init__()
        self.qkv = nn.Linear(dim,3*dim)
        self.proj = nn.Linear(dim,dim)

    def forward(self,x):
        b,n,d=x.shape
        q,k,v=self.qkv(x).reshape(b,n,3,16,64).permute(2,0,3,1,4).unbind()
        y=F.scaled_dot_product_attention(q,k,v)
        return self.proj(y.transpose(1,2).reshape(b,n,d))


class DinoBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1=nn.LayerNorm(1024,eps=1e-6)
        self.norm2=nn.LayerNorm(1024,eps=1e-6)
        self.attn=Attention()
        self.mlp=nn.ModuleDict({'fc1':nn.Linear(1024,4096),'fc2':nn.Linear(4096,1024)})
        self.ls1=nn.ParameterDict({'gamma':nn.Parameter(torch.ones(1024))})
        self.ls2=nn.ParameterDict({'gamma':nn.Parameter(torch.ones(1024))})

    def forward(self,x):
        x=x+self.ls1.gamma*self.attn(self.norm1(x))
        return x+self.ls2.gamma*self.mlp.fc2(F.gelu(self.mlp.fc1(self.norm2(x))))


class DinoLarge(nn.Module):
    def __init__(self):
        super().__init__()
        self.cls_token=nn.Parameter(torch.zeros(1,1,1024))
        self.pos_embed=nn.Parameter(torch.zeros(1,1370,1024))
        self.mask_token=nn.Parameter(torch.zeros(1,1024))
        self.patch_embed=nn.ModuleDict({'proj':nn.Conv2d(3,1024,14,14)})
        self.blocks=nn.ModuleList(DinoBlock() for _ in range(24))
        self.norm=nn.LayerNorm(1024,eps=1e-6)

    @torch.no_grad()
    def forward(self,img):
        x=self.patch_embed.proj(img)
        b,_,h,w=x.shape
        pos=self.pos_embed[:,1:].reshape(1,37,37,1024).permute(0,3,1,2).float()
        pos=F.interpolate(pos,scale_factor=((h+.1)/37,(w+.1)/37),mode='bicubic',align_corners=False)
        x=(x+pos.to(x.dtype)).flatten(2).transpose(1,2)
        token=(self.cls_token+self.pos_embed[:,:1]).to(x.dtype).expand(b,-1,-1)
        x=torch.cat([token,x],1)
        output=[]
        for i,block in enumerate(self.blocks):
            x=block(x)
            if i in (5,11,17,23):
                output.append(self.norm(x)[:,1:].transpose(1,2).reshape(b,1024,h,w))
        return output


def resize(x,size):
    return F.interpolate(x,size,mode='bilinear',align_corners=False)


class NativeHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.adapt=nn.ModuleList(nn.Sequential(nn.Conv2d(1024,96,1),nn.GroupNorm(8,96),nn.GELU(),conv(96,96)) for _ in range(4))
        self.context=nn.Sequential(conv(384,128),conv(128,96))
        self.half_rgb=nn.Sequential(conv(3,32,2),conv(32,32))
        self.quarter_rgb=nn.Sequential(conv(32,64,2),conv(64,64))
        self.coarse=nn.Sequential(conv(160,96),conv(96,64))
        self.coarse_scores=nn.Conv2d(64,4,1)
        self.detail_context=nn.Conv2d(64,24,1)
        self.subpixel=nn.Sequential(conv(56,48),nn.Conv2d(48,16*4,1),nn.PixelShuffle(2))
        # Each original pixel uses its RGB, local contrast and class scores.
        self.points=nn.Sequential(nn.Conv2d(26,24,1),nn.GELU(),nn.Conv2d(24,4,1))
        self.edge=nn.Conv2d(16,1,1)
        nn.init.zeros_(self.points[-1].weight)
        nn.init.zeros_(self.points[-1].bias)

    def forward(self,img,layers):
        half=self.half_rgb(img)
        quarter=self.quarter_rgb(half)
        ctx=self.context(torch.cat([proj(y) for proj,y in zip(self.adapt,layers)],1))
        coarse_features=self.coarse(torch.cat([resize(ctx,quarter.shape[-2:]),quarter],1))
        coarse=resize(self.coarse_scores(coarse_features).float(),img.shape[-2:])
        # The separately supervised coarse path is unchanged when the correction is toggled.
        detail=self.subpixel(torch.cat([resize(self.detail_context(coarse_features.detach()),half.shape[-2:]),half.detach()],1))
        detail=detail[:,:,:img.shape[-2],:img.shape[-1]]
        contrast=img-F.avg_pool2d(img,5,1,2,count_include_pad=False)
        residual=self.points(torch.cat([detail,img,contrast,coarse.detach()],1))
        return coarse,coarse.detach()+residual.float(),self.edge(detail).float()


class NativeExpert(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone=DinoLarge()
        self.head=NativeHead()

    def initialize(self):
        self.backbone.load_state_dict(torch.load(PRETRAIN,map_location='cpu',weights_only=True),strict=True)
        self.backbone.requires_grad_(False)
        return self

    def forward(self,img):
        # High-resolution RGB is preserved for the mask head. The context branch uses a smaller grid.
        h,w=img.shape[-2:]
        context_size=(max(14,round(.80*h/14)*14),max(14,round(.80*w/14)*14))
        return self.head(img,self.backbone(resize(img,context_size)))
