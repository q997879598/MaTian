"""Use a stride-two RGB detail path to correct dynamic obstacles and the static waterline."""
import torch
from torch import nn
from torch.nn import functional as F
from ..builder import SEGMENTORS
from .pixel_maritime_20261128 import PixelMaritime20261128
from .scale_refine_20261127 import ScaleRefine20261127


def block(cin,cout,k=3,stride=1):
    return nn.Sequential(nn.Conv2d(cin,cout,k,stride,padding=k//2,bias=False),
                         nn.GroupNorm(8,cout),nn.SiLU())


@SEGMENTORS.register_module()
class ShoreDetail20261128(PixelMaritime20261128):
    def __init__(self,**kwargs):
        super().__init__(**kwargs)
        c1,c2=self.decode_head.in_channels[:2]
        self.rgb_detail=block(3,24,3,2)
        self.level_detail=nn.ModuleList([block(c1,24,1),block(c2,16,1)])
        self.shore_detail=nn.Sequential(block(68,48),block(48,32),nn.Conv2d(32,4,1))
        nn.init.zeros_(self.shore_detail[-1].weight)
        nn.init.zeros_(self.shore_detail[-1].bias)
        self.register_buffer('detail_strength',torch.tensor(1.))

    def detail_maps(self,image,levels,four):
        rgb=self.rgb_detail(image)
        size=rgb.shape[-2:]
        def resize(value):return F.interpolate(value,size,mode='bilinear',align_corners=False)
        context=[resize(module(feat)) for module,feat in zip(self.level_detail,levels[:2])]
        return self.shore_detail(torch.cat([rgb,*context,resize(four.detach()).softmax(1)],dim=1))

    def native_logits(self,image,levels,high=True):
        four=self.decode_head.four_logits(levels)
        def resize(x):return F.interpolate(x,image.shape[-2:],mode='bilinear',align_corners=False)
        # Reproduce the parent's interpolation order at zero correction.
        sem=resize(self.decode_head.merge(four))
        odds=resize(four[:,3:4]-four[:,:1])
        if not high:
            return torch.cat([sem,odds],dim=1),None
        aux=resize(self.detail_maps(image,levels,four))
        tidal=2.5*aux[:,0:1].tanh()*aux[:,2:3].sigmoid()*self.detail_strength
        target=3.5*aux[:,1:2].tanh()*aux[:,3:4].sigmoid()*self.detail_strength
        # Static/dynamic conditional probabilities add up to the original obstacle mass.
        shift=torch.logaddexp(F.logsigmoid(-odds)+tidal,F.logsigmoid(odds)+target)
        raw=torch.cat([sem[:,:1]+shift,sem[:,1:],odds+target-tidal],1)
        return raw,aux

    def aug_test(self,imgs,img_metas,rescale=True):
        if len(imgs)!=4 or not rescale:raise ValueError('Use four unflipped inputs and original-size output')
        evidence=[]
        for i,(im,metas) in enumerate(zip(imgs,img_metas)):
            meta=metas[0]
            if im.shape[0]!=1 or meta.get('flip',False):raise ValueError('Expected one unflipped image.')
            raw,_=self.native_logits(im,self.extract_feat(im),high=i>=2)
            h,w=meta['img_shape'][:2]
            raw=F.interpolate(raw[:,:,:h,:w],meta['ori_shape'][:2],mode='bilinear',align_corners=False)
            sem=raw[:,:3].softmax(1)
            scores=torch.cat([sem,sem[:,:1]*raw[:,3:].sigmoid()],1)
            evidence.append(scores[0].mul(255).round().byte())
        return [ScaleRefine20261127.pixel_masks(self,torch.stack(evidence),[1.])[1.]]
