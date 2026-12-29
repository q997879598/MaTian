"""Compare the submitted coarse mask with dynamic-object evidence from smaller native tiles."""
from pathlib import Path

import cv2
import torch
from torch.nn import functional as F

from native_inference_261129 import NativeEnsemble, view

SETTINGS = {'submitted': (0., 0.), 'zoom35': (.35, 0.),
            'zoom60': (.60, 0.), 'zoom60_recall': (.60, .14)}


def starts(length, tile):
    last = length - tile
    return sorted({0, last // 2, last})


@torch.inference_mode()
def tile_evidence(model, bgr):
    height, width = bgr.shape[:2]
    th, tw = max(1, round(.38 * height)), max(1, round(.38 * width))
    wy = torch.hann_window(th + 2, periodic=False, device='cuda')[1:-1].clamp_min(.10)
    wx = torch.hann_window(tw + 2, periodic=False, device='cuda')[1:-1].clamp_min(.10)
    window = wy[:, None] * wx[None, :]
    total = torch.zeros((3, height, width), device='cuda')
    weight = torch.zeros((height, width), device='cuda')
    rgb = bgr[:, :, ::-1]
    for y in starts(height, th):
        for x in starts(width, tw):
            sl = (slice(y, y + th), slice(x, x + tw))
            coarse = view(model, rgb[sl], 560, 840)[0]
            # Three planes suffice: obstacle-water margin, dynamic and water probabilities.
            total[(slice(None), *sl)] += window * torch.stack(
                (coarse[0] + coarse[3] - coarse[1], coarse[3], coarse[1]))
            weight[sl] += window
    return total / weight


class WaterZoom:
    def __init__(self):
        self.net = NativeEnsemble()

    @torch.inference_mode()
    def evidence(self, image):
        bgr = cv2.imread(str(image)) if isinstance(image, (str, Path)) else image
        if bgr is None:
            raise ValueError('Unreadable image')
        anchor, coarse, _, size = self.net.evidence(bgr)
        base = anchor.lerp(coarse, .35)
        h, w = base.shape[1:]
        if bgr.shape[:2] != (h, w):
            bgr = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA)
        detail = tile_evidence(self.net.large, bgr)
        return base, detail, size

    @staticmethod
    @torch.inference_mode()
    def mask(evidence, method):
        base, detail, size = evidence
        strength, bias = SETTINGS[method]
        scores = base
        if strength:
            margin, dynamic, water = detail.unbind()
            # Restrict corrections to water/obstacle decisions with local dynamic evidence.
            # Swapping score mass preserves the sum and leaves the sky score intact.
            gate = (2.5 * dynamic).clamp(max=1.) * (base[1] >= base[2]) * (dynamic >= .10)
            old_margin = base[0] - base[1]
            shift = .5 * strength * gate * (margin + bias * (dynamic + water) - old_margin)
            shift = torch.minimum(torch.maximum(shift, -base[0]), base[1])
            scores = torch.stack((base[0] + shift, base[1] - shift, base[2]))
        if tuple(scores.shape[1:]) != tuple(size):
            scores = F.interpolate(scores[None], size, mode='bilinear', align_corners=False)[0]
        return scores.argmax(0).byte().cpu().numpy()

    def predict(self, image, method):
        return self.mask(self.evidence(image), method)
