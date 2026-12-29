"""Use a local zoom to complete existing obstacles and filter new isolated water detections."""
import cv2
import numpy as np
import torch
from torch.nn import functional as F

from water_zoom_261129 import WaterZoom


def supports(base, zoom, base_probability, dynamic_probability):
    additions = ((base == 1) & (zoom == 0)).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(additions, connectivity=8)
    if count == 1:
        return base, base
    border = cv2.dilate((base == 0).astype(np.uint8), np.ones((3, 3), np.uint8))
    touching = np.bincount(labels[border != 0], minlength=count) > 0
    touching[0] = False
    area = stats[:, cv2.CC_STAT_AREA].clip(min=1)
    active = additions != 0
    ids = labels[active]
    dyn = np.bincount(ids, weights=dynamic_probability[active], minlength=count) / area
    old = np.bincount(ids, weights=base_probability[active], minlength=count) / area
    compact = np.hypot(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]) <= 48.
    trusted = (area >= 3) & compact & (dyn >= .80) & (old >= .25)
    trusted[0] = False
    growth = base.copy()
    growth[touching[labels]] = 0
    confirmed = growth.copy()
    confirmed[trusted[labels]] = 0
    return growth, confirmed


class SupportedZoom(WaterZoom):
    @torch.inference_mode()
    def evidence(self, image):
        ev = super().evidence(image)
        base, detail, size = ev
        probs = torch.stack((base[0], detail[1]))
        if tuple(probs.shape[1:]) != tuple(size):
            probs = F.interpolate(probs[None], size, mode='bilinear', align_corners=False)[0]
        old, dyn = probs.float().cpu().numpy()
        original = WaterZoom.mask(ev, 'submitted')
        masks = {'submitted': original}
        for strength in ('35', '60'):
            proposal = WaterZoom.mask(ev, 'zoom' + strength)
            masks['growth'+strength], masks['confirmed'+strength] = supports(original, proposal, old, dyn)
        return masks

    @staticmethod
    def mask(evidence, method):
        return evidence[method]
