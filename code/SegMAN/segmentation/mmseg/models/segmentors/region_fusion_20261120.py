"""Verify small obstacle components against scale support before accepting them."""
import cv2
import numpy as np
import torch
from torch import nn

from ..builder import SEGMENTORS
from .obstacle_fusion_20261120 import ObstacleFusion20261120


def component_features(mask, features, background):
    h,w = mask.shape
    n, ids, stats, centers = cv2.connectedComponentsWithStats(
        np.ascontiguousarray(mask == 0,dtype=np.uint8), connectivity=8)
    flat=ids.ravel()
    areas=stats[:,cv2.CC_STAT_AREA].astype(np.float64).clip(1)
    def mean(values):
        return np.bincount(flat,weights=values.ravel(),minlength=n)/areas
    water=mean(background==1)
    eligible=np.flatnonzero((np.arange(n)>0) & (areas <= .005*h*w) & (water>=.65))
    if not len(eligible):
        return ids,eligible,np.empty((0,14),np.float32)
    widths=stats[:,cv2.CC_STAT_WIDTH].clip(1)
    heights=stats[:,cv2.CC_STAT_HEIGHT].clip(1)
    columns=[np.log1p(areas*512*384/(w*h))/6, np.log(widths/heights)/4,
             areas/(widths*heights),centers[:,1]/h,water]
    for i in range(3):
        columns.extend([mean(features[:,:,i]),mean(features[:,:,i]>0)])
    columns.extend([mean(features[:,:,i]) for i in (3,4,5)])
    values=np.stack(columns,axis=1)[eligible].astype(np.float32)
    if not np.isfinite(values).all():
        raise ValueError('Non-finite component features')
    return ids,eligible,values


@SEGMENTORS.register_module()
class RegionFusion20261120(ObstacleFusion20261120):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.region_keep = nn.Sequential(nn.Linear(14,24),nn.ReLU(),nn.Linear(24,1))
        self.register_buffer('keep_cutoff',torch.tensor(0.0))

    def verify(self, x, b, pred):
        result=pred.clone()
        for i in range(len(pred)):
            ids,eligible,rows=component_features(pred[i].cpu().numpy(),x[i].cpu().numpy(),b[i].cpu().numpy())
            if len(rows):
                logits=self.region_keep(torch.from_numpy(rows).to(x.device)).flatten()
                reject=eligible[(logits.sigmoid()<self.keep_cutoff).cpu().numpy()]
                if len(reject):
                    remove=torch.from_numpy(np.isin(ids,reject)).to(x.device)
                    result[i]=torch.where(remove,b[i],result[i])
        return result

    def classify(self, features, margin, background):
        pred=super().classify(features,margin,background)
        return self.verify(features,background,pred)
