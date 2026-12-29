"""Joint SegMAN encoder adaptation and fine-resolution static/dynamic obstacle decoding."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from ..builder import SEGMENTORS, HEADS
from ..decode_heads.segman_decoder import SegMANDecoder
from .encoder_decoder import EncoderDecoder


class ContrastAdapter(nn.Module):
    """Expose local feature contrast before the next downsampling stage."""
    def __init__(self, channels):
        super().__init__()
        self.down = nn.Conv2d(channels, 32, 1)
        self.spatial = nn.Conv2d(32, 32, 3, padding=1, groups=32)
        self.up = nn.Conv2d(32, channels, 1)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x):
        f = self.down(x)
        avg = F.avg_pool2d(f,5,stride=1,padding=2,count_include_pad=False)
        sd = (F.avg_pool2d(f.square(),5,stride=1,padding=2,count_include_pad=False)
              - avg.square()).clamp_min(1e-4).sqrt()
        contrast = (f-avg)/(sd+.1)
        return x + self.up(F.gelu(self.spatial(contrast)))


@HEADS.register_module()
class JointMaritimeHead20261124(SegMANDecoder):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        c1,c2 = self.in_channels[:2]
        self.detail_fusion = nn.ModuleList([
            nn.Sequential(nn.Conv2d(c,48,1,bias=False),nn.GroupNorm(8,48),nn.GELU())
            for c in (c1,c2,self.embed_dim)])
        self.refine = nn.Sequential(nn.Conv2d(144,64,3,padding=1,bias=False),nn.GroupNorm(8,64),
                                    nn.GELU(),nn.Conv2d(64,4,1))
        nn.init.zeros_(self.refine[-1].weight)
        nn.init.zeros_(self.refine[-1].bias)

    def four_logits(self, inputs):
        levels=self._transform_inputs(inputs)
        context=self.forward_winssm(*self.forward_mlp_decoder(levels))
        size=levels[0].shape[-2:]
        def resize(x):
            return F.interpolate(x,size=size,mode='bilinear',align_corners=False)
        detail=torch.cat([resize(proj(x)) for proj,x in
                          zip(self.detail_fusion,(levels[0],levels[1],context))],1)
        coarse=resize(self.cls_seg(context))
        half=coarse[:,:1]-math.log(2)
        return torch.cat((half,coarse[:,1:],half),1)+self.refine(detail)

    @staticmethod
    def merge(logits):
        obstacle=torch.logaddexp(logits[:,:1],logits[:,3:4])
        return torch.cat((obstacle,logits[:,1:3]),1)

    def forward(self, inputs):
        return self.merge(self.four_logits(inputs))


@SEGMENTORS.register_module()
class JointMaritime20261124(EncoderDecoder):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.backbone.contrast_adapters=nn.ModuleList([ContrastAdapter(c)
                                                      for c in self.decode_head.in_channels[:2]])

    def extract_feat(self, image):
        backbone=self.backbone
        x=backbone.patch_embed(image)
        features=[]
        for idx,stage in enumerate(backbone.layers):
            x=stage(x)
            if idx in (0,2):
                x=backbone.contrast_adapters[idx//2](x)
            if idx%2==0:
                features.append(x)
        return features
