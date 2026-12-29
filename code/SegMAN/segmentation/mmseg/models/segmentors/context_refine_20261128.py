"""Refine obstacle probabilities at native image resolution from RGB and three SegMAN views."""
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from mmseg.datasets.builder import PIPELINES
from ..builder import SEGMENTORS
from .joint_maritime_20261124 import JointMaritime20261124
from .scale_refine_20261127 import scale_evidence


@PIPELINES.register_module()
class KeepOriginalColor20261128:
    def __call__(self, results):
        results['original_bgr'] = results['img']
        return results


def pack_evidence(bgr, q):
    """Byte packing shared by training, calibration and deployment."""
    h,w = bgr.shape[:2]
    if q.shape[:2] != (3,4) or q.shape[-2:] != (h,w):
        raise ValueError('Misaligned multi-scale probabilities and native RGB.')
    return np.concatenate([bgr[:,:,::-1].transpose(2,0,1),q.reshape(12,h,w)])


class LocalContext(nn.Module):
    def __init__(self):
        super().__init__()
        # No spatial normalization: a tile and a full frame have identical statistics.
        self.fine = nn.Sequential(nn.Conv2d(15,20,3,padding=1),nn.SiLU())
        self.context = nn.Sequential(
            nn.Conv2d(20,28,3,stride=2,padding=1),nn.SiLU(),
            nn.Conv2d(28,28,3,dilation=2,padding=2),nn.SiLU(),
            nn.Conv2d(28,28,3,dilation=4,padding=4),nn.SiLU(),
            nn.Conv2d(28,28,3,dilation=2,padding=2),nn.SiLU())
        self.out = nn.Sequential(nn.Conv2d(48,20,3,padding=1),nn.SiLU(),nn.Conv2d(20,1,1))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, x):
        f = self.fine(x*2-1)
        c = self.context(f)
        c = F.interpolate(c,scale_factor=2,mode='bilinear',align_corners=False)
        c = c[:,:,:f.shape[-2],:f.shape[-1]]
        return 5*self.out(torch.cat([f,c],dim=1)).tanh()


def parent_prob(x):
    return (x[:,3:6]+x[:,7:10]+x[:,11:14])/3


def corrected(base, adjustment, strength, offset):
    logits = base.clamp_min(.002).log()
    # Suppress changes over confident open sky.
    gate = (1-base[:,2:3]).clamp(0,1)
    return torch.cat([logits[:,:1]+gate*(strength*adjustment+offset),logits[:,1:]],dim=1)


@SEGMENTORS.register_module()
class ContextRefine20261128(JointMaritime20261124):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.context_refiner = LocalContext()
        self.register_buffer('context_setting',torch.tensor([1.,0.]))

    def masks(self, packed, settings):
        _,h,w = packed.shape
        masks = {k:np.empty((h,w),np.uint8) for k in settings}
        device = self.context_setting.device
        # All tile origins have identical stride-two phase, with 32 px of context.
        for top in range(0,h,384):
            for left in range(0,w,640):
                bottom,right = min(h,top+384),min(w,left+640)
                y,x = max(0,top-32),max(0,left-32)
                tile = np.ascontiguousarray(packed[:,y:min(h,bottom+32),x:min(w,right+32)])
                t = torch.from_numpy(tile).to(device).float().unsqueeze(0)/255.
                residual = self.context_refiner(t)[:,:,top-y:bottom-y,left-x:right-x]
                base = parent_prob(t)[:,:,top-y:bottom-y,left-x:right-x]
                for k,(strength,offset) in settings.items():
                    pred=corrected(base,residual,strength,offset).argmax(1)[0]
                    masks[k][top:bottom,left:right]=pred.byte().cpu().numpy()
        return masks

    def aug_test(self, imgs, img_metas, rescale=True):
        if not rescale or len(imgs)!=3:
            raise ValueError('Expected three scales and original-size output.')
        q = scale_evidence(self,imgs,img_metas).cpu().numpy()
        pack = pack_evidence(img_metas[0][0]['original_bgr'],q)
        return [self.masks(pack,{'active':self.context_setting.tolist()})['active']]
