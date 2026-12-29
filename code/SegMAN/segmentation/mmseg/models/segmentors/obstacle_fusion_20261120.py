"""Calibrate obstacle evidence across resolutions while preserving water/sky ordering."""
import torch
from torch import nn
from torch.nn import functional as F

from ..builder import SEGMENTORS
from .waterline_scales_20261119 import WaterlineScales20261119


class ObstacleCalibration(nn.Module):
    def __init__(self):
        super().__init__()
        self.residual = nn.Sequential(nn.Linear(6, 12), nn.ReLU(), nn.Linear(12, 1))
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)
        self.offset = nn.Parameter(torch.zeros(()))

    def forward(self, features):
        return 2 * self.residual(features).squeeze(-1).tanh()


@SEGMENTORS.register_module()
class ObstacleFusion20261120(WaterlineScales20261119):
    def __init__(self, fusion_mode='learned', **kwargs):
        super().__init__(**kwargs)
        if fusion_mode not in ('learned', 'offset'):
            raise ValueError(fusion_mode)
        self.fusion_mode = fusion_mode
        self.obstacle_calibration = ObstacleCalibration()

    def evidence(self, imgs, metas):
        if len(imgs) != 3:
            raise ValueError('Three configured inference scales are required')
        pred = [self.inference(x, m, rescale=True) for x, m in zip(imgs, metas)]
        background = pred[0][:, 1:].argmax(1) + 1
        total = sum(pred)
        margin = total[:, 0].clamp_min(1e-7).log() - total[:, 1:].amax(1).clamp_min(1e-7).log()
        fine = pred[-1][:, :1]
        local = F.avg_pool2d(fine, 8, 8, ceil_mode=True)
        local = F.interpolate(local, size=fine.shape[-2:], mode='bilinear', align_corners=False)
        features = [p[:, 0] - p[:, 1:].amax(1) for p in pred]
        features += [pred[0][:, 1] - pred[0][:, 2], fine[:, 0] - local[:, 0], local[:, 0]]
        return torch.stack(features, dim=-1), margin, background

    def classify(self, features, margin, background):
        if self.fusion_mode == 'offset':
            return background.masked_fill(margin + self.obstacle_calibration.offset >= 0, 0)
        # Work in strips so native-resolution images need little temporary memory.
        result = background.clone()
        for y in range(0, result.shape[1], 128):
            band = slice(y, y + 128)
            delta = self.obstacle_calibration(features[:, band])
            result[:, band].masked_fill_(margin[:, band] + delta >= 0, 0)
        return result

    def aug_test(self, imgs, img_metas, rescale=True):
        if not rescale:
            raise ValueError('Native-resolution fusion requires rescale=True')
        return list(self.classify(*self.evidence(imgs, img_metas)).cpu().numpy())
