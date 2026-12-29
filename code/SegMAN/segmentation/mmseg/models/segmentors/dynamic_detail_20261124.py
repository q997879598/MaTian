"""Propose dynamic obstacles from high-resolution crops independently of the base mask."""
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from ..builder import SEGMENTORS
from .region_fusion_20261120 import RegionFusion20261120


def block(c_in, c_out, kernel=3):
    return nn.Sequential(nn.Conv2d(c_in, c_out, kernel, padding=kernel//2, bias=False),
                         nn.GroupNorm(8, c_out), nn.GELU())


@SEGMENTORS.register_module()
class DynamicDetail20261124(RegionFusion20261120):
    tile_hw = (384, 512)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        c1, c2 = self.decode_head.in_channels[:2]
        self.dynamic_head = nn.ModuleDict({
            'detail': block(c1, 32, 1), 'context': block(c2, 32, 1),
            'image': block(3, 16), 'mask': nn.Sequential(block(80, 32), nn.Conv2d(32, 1, 1))})
        self.register_buffer('dynamic_cutoff', torch.tensor(0.90))
        self.register_buffer('use_region_gate',torch.tensor(False))
        self.register_buffer('gate_mean',torch.zeros(13))
        self.register_buffer('gate_std',torch.ones(13))
        self.register_buffer('gate_weight',torch.zeros(13))
        self.register_buffer('gate_bias',torch.tensor(0.))
        self.register_buffer('gate_cutoff',torch.tensor(.5))

    def tile_logits(self, images):
        with torch.no_grad():
            f1, f2 = self.extract_feat(images)[:2]
        head = self.dynamic_head
        detail = head['detail'](f1)
        context = F.interpolate(head['context'](f2), size=detail.shape[-2:],
                                mode='bilinear', align_corners=False)
        # Preserve a half-resolution RGB path for sub-stride targets.
        high = head['image'](F.avg_pool2d(images, 2))
        fused = F.interpolate(torch.cat([detail, context], 1), size=high.shape[-2:],
                              mode='bilinear', align_corners=False)
        return F.interpolate(head['mask'](torch.cat([fused, high], 1)), size=images.shape[-2:],
                             mode='bilinear', align_corners=False)

    def tiled_scores(self, image, meta):
        h,w = meta['img_shape'][:2]
        ph,pw = self.tile_hw
        canvas = F.pad(image[:, :, :h, :w], (0,max(0,pw-w),0,max(0,ph-h)))
        height,width = canvas.shape[-2:]
        def starts(length, window):
            return sorted(set([*range(0,length-window+1,window*3//4),length-window]))
        grid = [(y,x) for y in starts(height,ph) for x in starts(width,pw)]
        scores = canvas.new_zeros(1,1,height,width)
        counts = torch.zeros_like(scores)
        a = torch.hann_window(ph, periodic=False,device=image.device).clamp_min(.05)
        b = torch.hann_window(pw, periodic=False,device=image.device).clamp_min(.05)
        weight = a[:,None]*b
        for i in range(0,len(grid),4):
            positions = grid[i:i+4]
            crops = torch.cat([canvas[:,:,y:y+ph,x:x+pw] for y,x in positions])
            probs = self.tile_logits(crops).sigmoid()
            for j,(y,x) in enumerate(positions):
                scores[:,:,y:y+ph,x:x+pw] += probs[j:j+1]*weight
                counts[:,:,y:y+ph,x:x+pw] += weight
        return F.interpolate((scores/counts)[:,:,:h,:w],size=meta['ori_shape'][:2],
                             mode='bilinear',align_corners=False)[0,0]

    def predict_parts(self, imgs, metas):
        if len(imgs)!=4 or imgs[0].shape[0]!=1:
            raise ValueError('Use four configured scales and one image per inference call')
        base = self.classify(*self.evidence(imgs[:3],metas[:3]))[0]
        return base,self.tiled_scores(imgs[3],metas[3][0])

    def proposals(self, imgs, metas):
        features,margin,bg=self.evidence(imgs[:3],metas[:3])
        base=self.classify(features,margin,bg)[0].byte().cpu().numpy()
        score=self.tiled_scores(imgs[3],metas[3][0]).cpu().numpy()
        mask=(base==1)&(score>=.70)
        n,ids,stats,centers=cv2.connectedComponentsWithStats(mask.astype(np.uint8),connectivity=8)
        area=stats[:,cv2.CC_STAT_AREA].astype(np.float64).clip(1)
        keep=np.flatnonzero((np.arange(n)>0)&(area>=2)&(area<=.005*ids.size))
        if not len(keep):
            return base,ids,keep,np.empty((0,13),np.float32)
        # Aggregate posterior evidence on candidate pixels only.
        y,x=np.nonzero(mask)
        index=ids[y,x]
        def avg(v):
            return np.bincount(index,weights=v,minlength=n)/area
        h,w=base.shape
        widths=stats[:,cv2.CC_STAT_WIDTH].clip(1)
        heights=stats[:,cv2.CC_STAT_HEIGHT].clip(1)
        peak=np.zeros(n,np.float32)
        np.maximum.at(peak,index,score[y,x])
        xx=features[0,y,x].cpu().numpy()
        near=cv2.dilate((base==0).astype(np.uint8),np.ones((7,7),np.uint8))
        columns=[np.log1p(area*512*384/(w*h)),np.log(widths/heights),area/(widths*heights),
                 centers[:,1]/h,avg(score[y,x]),peak,avg(near[y,x]),avg(margin[0,y,x].cpu().numpy())]
        columns.extend(avg(xx[:,j]) for j in (0,1,2,3,4))
        rows=np.stack(columns,axis=1)[keep].astype(np.float32)
        if not np.isfinite(rows).all():
            raise ValueError("Non-finite candidate descriptors")
        return base,ids,keep,rows

    def proposal_scores(self, features):
        f=torch.as_tensor(features,device=self.gate_mean.device)
        logit=((f-self.gate_mean)/self.gate_std).clamp(-8,8)@self.gate_weight+self.gate_bias
        return logit.sigmoid().cpu().numpy()

    @staticmethod
    def merge_regions(base,ids,keep,prob,cutoff):
        result=base.copy()
        selected=keep[prob>=cutoff]
        if len(selected):
            table=np.zeros(int(ids.max())+1,dtype=bool)
            table[selected]=True
            result[table[ids]]=0
        return result

    def aug_test(self, imgs, img_metas, rescale=True):
        if not rescale:
            raise ValueError('Output is defined in original image coordinates')
        if self.use_region_gate.item():
            base,ids,keep,features=self.proposals(imgs,img_metas)
            return [self.merge_regions(base,ids,keep,self.proposal_scores(features),self.gate_cutoff.item())]
        base, scores = self.predict_parts(imgs,img_metas)
        return [base.masked_fill((base==1)&(scores>=self.dynamic_cutoff),0).cpu().numpy()]
