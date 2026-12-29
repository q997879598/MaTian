"""Scale-adaptive semantic fusion and learned verification of small waterborne regions."""
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from ..builder import SEGMENTORS
from .joint_maritime_20261124 import JointMaritime20261124


def scale_evidence(model, imgs, metas):
    """Return S x 4 x H x W byte probabilities: obstacle, water, sky and dynamic."""
    output = []
    for image, metadata in zip(imgs, metas):
        meta = metadata[0]
        if image.shape[0] != 1 or meta.get('flip', False):
            raise ValueError('The refinement uses one unflipped scene per batch.')
        four = model.decode_head.four_logits(model.extract_feat(image))
        # Match the parent three-class interpolation; recover the conditional
        # dynamic/static probability from the difference of pre-merge logits.
        raw = torch.cat((model.decode_head.merge(four), four[:,3:4]-four[:,:1]),1)
        raw = F.interpolate(raw, image.shape[-2:], mode='bilinear', align_corners=False)
        h,w = meta['img_shape'][:2]
        raw = F.interpolate(raw[:,:,:h,:w], meta['ori_shape'][:2], mode='bilinear', align_corners=False)
        sem = raw[:,:3].softmax(1)
        prob = torch.cat((sem, sem[:,:1]*raw[:,3:4].sigmoid()),1)
        output.append(prob[0].mul(255).round().to(torch.uint8))
    return torch.stack(output)


class PixelFusion(nn.Module):
    """Learn local reliability of four views, with a bounded class correction."""
    def __init__(self):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(16,32), nn.GELU(), nn.Linear(32,7))
        nn.init.zeros_(self.project[-1].weight)
        nn.init.zeros_(self.project[-1].bias)

    def forward(self, x):
        outputs = self.project(x.flatten(1))
        weights = outputs[:,:4].softmax(1)
        scores = (weights.unsqueeze(-1) * x[:,:,:3]).sum(1)
        return scores.clamp_min(1e-5).log() + 0.9 * outputs[:,4:].tanh()


def candidates(q):
    # Components in which the strongest view sees an obstacle and the competing
    # background is water. Large shore-connected regions stay with the pixel head.
    water = q[:,1].sum(0,dtype=np.int16) >= q[:,2].sum(0,dtype=np.int16)
    peak = q[:,0].max(0)
    n, ids, stats, centroids = cv2.connectedComponentsWithStats(
        ((peak >= 86) & water).astype(np.uint8), connectivity=8)
    area = stats[:,cv2.CC_STAT_AREA]
    keep = np.flatnonzero((np.arange(n)>0) & (area>=2) & (area<=0.009*ids.size))
    table = np.zeros(n,np.int32)
    table[keep] = np.arange(1,len(keep)+1)
    ids = table[ids]
    if not len(keep):
        return ids, peak, np.empty((0,29),np.float32)
    y,x = np.nonzero(ids)
    index = ids[y,x]-1
    size = area[keep]
    width = stats[keep,cv2.CC_STAT_WIDTH]
    height = stats[keep,cv2.CC_STAT_HEIGHT]
    h,w = ids.shape
    def avg(v):
        return np.bincount(index,weights=v,minlength=len(keep))/size
    def maximum(v):
        m=np.zeros(len(keep),np.float32)
        np.maximum.at(m,index,v)
        return m
    cols = [np.log1p(size*1e6/(h*w)), np.log(width/height), size/(width*height),
            centroids[keep,1]/h, np.log1p(height*1000/h)]
    for scale in range(4):
        obs = q[scale,0,y,x].astype(np.float32)/255
        dyn = q[scale,3,y,x].astype(np.float32)/255
        cols.extend([avg(obs),maximum(obs),avg(dyn),maximum(dyn),avg(obs>=0.5),avg(obs>=0.8)])
    return ids, peak, np.stack(cols,1).astype(np.float32)


@SEGMENTORS.register_module()
class ScaleRefine20261127(JointMaritime20261124):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.pixel_fusion = PixelFusion()
        self.verifier = nn.Sequential(nn.Linear(29,24),nn.GELU(),nn.Linear(24,1))
        self.register_buffer('region_mean',torch.zeros(29))
        self.register_buffer('region_std',torch.ones(29))
        self.register_buffer('settings',torch.tensor([1.,0.35,0.65,0.52]))

    def region_probability(self, rows):
        x = torch.as_tensor(rows,device=self.region_mean.device)
        return self.verifier(((x-self.region_mean)/self.region_std).clamp(-8,8)).sigmoid().flatten()

    def pixel_masks(self, q, blends):
        """Strip-wise application avoids a full-resolution hidden activation tensor."""
        _,_,h,w = q.shape
        outs = {a:np.empty((h,w),np.uint8) for a in blends}
        for y in range(0,h,64):
            strip = q[:,:,y:y+64,:].permute(2,3,0,1).reshape(-1,4,4).float()/255
            parent = strip[:,:3,:3].mean(1)
            learned = self.pixel_fusion(strip).softmax(1)
            for a in blends:
                pred=torch.lerp(parent,learned,a).argmax(1).reshape(-1,w)
                outs[a][y:y+64] = pred.to(torch.uint8).cpu().numpy()
        return outs

    @staticmethod
    def verify(mask, ids, peak, probability, reject, accept, expansion):
        if not probability.size:
            return mask.copy()
        # Background component ID 0 neither rejects nor proposes a pixel.
        rejected=np.r_[False,probability<reject]
        accepted=np.r_[False,probability>=accept]
        pred=mask.copy()
        pred[(pred==0)&rejected[ids]]=1
        pred[(pred==1)&accepted[ids]&(peak>=round(255*expansion))]=0
        return pred

    def aug_test(self, imgs, img_metas, rescale=True):
        if not rescale or len(imgs)!=4:
            raise ValueError('Use the four configured scales, with original-size output.')
        q=scale_evidence(self,imgs,img_metas)
        blend, reject, accept, expansion = self.settings.tolist()
        mask=self.pixel_masks(q,[blend])[blend]
        ids,peak,rows=candidates(q.cpu().numpy())
        prob=self.region_probability(rows).detach().cpu().numpy()
        return [self.verify(mask,ids,peak,prob,reject,accept,expansion)]
