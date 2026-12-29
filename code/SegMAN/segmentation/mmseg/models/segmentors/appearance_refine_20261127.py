"""Use the original image around each obstacle proposal to refine its reliability."""
import cv2
import numpy as np
import torch
from torch import nn

from ..builder import SEGMENTORS
from .scale_refine_20261127 import ScaleRefine20261127, candidates, scale_evidence


def proposal_crops(bgr, q, ids, keep):
    """Extract centered RGB, obstacle and dynamic evidence and component shape."""
    n = int(ids.max())
    width = 32
    crops = np.empty((len(keep), 6, width, width), np.uint8)
    if not len(keep):
        return crops
    ys, xs = np.nonzero(ids)
    index = ids[ys, xs] - 1
    h, w = ids.shape
    left = np.full(n, w); top = np.full(n, h)
    right = np.zeros(n, int); bottom = np.zeros(n, int)
    np.minimum.at(left,index,xs); np.minimum.at(top,index,ys)
    np.maximum.at(right,index,xs); np.maximum.at(bottom,index,ys)
    peak = q[:,0].max(0)
    dynamic = q[:,3].max(0)
    for j, k in enumerate(keep):
        side = max(12, int(1.9*max(right[k]-left[k]+1,bottom[k]-top[k]+1)))
        cx = (left[k]+right[k]+1)//2; cy = (top[k]+bottom[k]+1)//2
        x = max(0,cx-side//2); y = max(0,cy-side//2)
        sl = np.s_[y:min(h,cy+(side+1)//2), x:min(w,cx+(side+1)//2)]
        def resize(a):
            return cv2.resize(a[sl],(width,width),interpolation=cv2.INTER_AREA)
        crops[j,:3] = resize(bgr)[:,:,::-1].transpose(2,0,1)
        crops[j,3] = resize(peak)
        crops[j,4] = resize(dynamic)
        crops[j,5] = cv2.resize((ids[sl]==k+1).astype(np.uint8)*255,(width,width),interpolation=cv2.INTER_AREA)
    return crops


@SEGMENTORS.register_module()
class AppearanceRefine20261127(ScaleRefine20261127):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.appearance = nn.Sequential(
            nn.Conv2d(6,16,3,padding=1),nn.GroupNorm(4,16),nn.SiLU(),nn.AvgPool2d(2),
            nn.Conv2d(16,24,3,padding=1),nn.GroupNorm(4,24),nn.SiLU(),nn.AvgPool2d(2),
            nn.Conv2d(24,32,3,padding=1),nn.GroupNorm(4,32),nn.SiLU(),nn.AdaptiveAvgPool2d(2),
            nn.Flatten(),nn.Linear(128,32),nn.SiLU(),nn.Dropout(.12),nn.Linear(32,1))
        self.register_buffer('appearance_weight',torch.tensor(.5))

    def appearance_logits(self, crops):
        x = crops.float()/255.
        return self.appearance((x-.5)*2).flatten()

    def aug_test(self, imgs, img_metas, rescale=True):
        if not rescale or len(imgs)!=4:
            raise ValueError('Use the four configured unflipped scales with original-size output.')
        # The normal file and ndarray inference pipelines provide the original filename
        # or tensor, respectively. The full-resolution color crop is part of this model.
        q = scale_evidence(self, imgs, img_metas)
        b,r,a,e = self.settings.tolist()
        mask = self.pixel_masks(q,[b])[b]
        evidence = q.cpu().numpy()
        ids,peak,rows = candidates(evidence)
        base = self.region_probability(rows)
        weight = float(self.appearance_weight)
        if len(rows) and weight:
            meta = img_metas[-1][0]
            bgr = cv2.imread(meta['filename'],cv2.IMREAD_COLOR) if meta.get('filename') else None
            if bgr is None:
                norm = meta['img_norm_cfg']
                height,width = meta['img_shape'][:2]
                pixels = imgs[-1][0,:,:height,:width].permute(1,2,0).cpu().numpy()
                pixels = pixels*norm['std']+norm['mean']
                if norm.get('to_rgb',True):
                    pixels = pixels[:,:,::-1]
                bgr = cv2.resize(pixels.clip(0,255).astype(np.uint8),(ids.shape[1],ids.shape[0]))
            cropped = proposal_crops(bgr,evidence,ids,np.arange(len(rows)))
            crops = torch.from_numpy(cropped).to(q.device)
            appearance = torch.cat([self.appearance_logits(batch) for batch in crops.split(256)])
            base = torch.lerp(torch.logit(base,eps=1e-5),appearance,weight).sigmoid()
        return [self.verify(mask,ids,peak,base.detach().cpu().numpy(),r,a,e)]
