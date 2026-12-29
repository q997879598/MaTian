"""Single-image, frozen-ensemble refinement for water edges and small obstacles."""
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from cache_review_261212 import DEST, ReviewEvidence

BEST = DEST/'review_ema_261212.pth'
# The first threshold permits water -> obstacle, the second obstacle -> water.
# Limits are frozen before looking at any validation prediction.
POLICIES = {
    'strict': (.82, .16),
    'balanced': (.69, .25),
    'boundary': (.60, .33),
    'precision': (.74, .34),
}


def inputs(bgr, ev):
    if bgr.shape[:2] != ev.shape[1:]:
        raise ValueError('image and evidence are not aligned')
    # The exact baseline mask is used only as a reference for the final decision.
    rgb = np.ascontiguousarray(bgr[:, :, ::-1].transpose(2, 0, 1))
    return np.concatenate((rgb, ev[4:11]))


class ReviewHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.start = nn.Conv2d(13, 24, 3, padding=1)
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.Conv2d(24, 24, 3, padding=d, dilation=d, bias=False),
                          nn.BatchNorm2d(24), nn.SiLU(),
                          nn.Conv2d(24, 24, 1)) for d in [1, 2, 4, 2, 1]
        ])
        self.out = nn.Conv2d(24, 2, 1)

    def forward(self, x):
        x = x.float() / 255
        color = x[:, :3]
        high = color - F.avg_pool2d(color, 5, 1, 2, count_include_pad=False)
        x = self.start(torch.cat((x-.5, high*3), 1))
        for block in self.blocks:
            x = x + block(x)
        return self.out(F.silu(x)).float()


@torch.inference_mode()
def confidence(model, features):
    # Full-width strips with an overlap larger than the receptive field radius.
    height = features.shape[1]
    result = []
    for y in range(0, height, 384):
        start = max(0, y-16)
        x = torch.from_numpy(features[:,start:y+400]).unsqueeze(0).cuda()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            scores = model(x)[0, 0, y-start:y-start+384].sigmoid()
        result.append(scores.cpu().numpy())
    return np.concatenate(result)


def refine(ev, prob, policy):
    ref = ev[1]
    if policy == 'reference':
        return ref.copy()
    add, remove = POLICIES[policy]
    base, local, anchor, large, fine, local_water, water = ev[4:11]
    # Keep the sky and confident obstacle cores. Only revise the water interface
    # or small candidate regions already supported by the frozen ensemble.
    rim = cv2.dilate((ref == 0).astype(np.uint8), np.ones((5, 5), np.uint8)) != 0
    support = (local >= 65) & ((base >= 28) | (large >= 65))
    grow = (ref == 1) & (prob >= add) & (rim | support)
    strong = ((anchor >= 205) & (large >= 205)) | ((local >= 225) & (base >= 160))
    trim = (ref == 0) & (water >= 20) & (prob < remove) & ~strong
    out = ref.copy()
    out[trim] = 1
    out[grow] = 0
    return out


class ReviewedModel:
    def __init__(self, candidate=False):
        import json
        decision = json.loads((DEST/'decision_261212.json').read_text())
        self.policy = decision['candidate' if candidate else 'recommended']
        self.net = ReviewEvidence()
        if self.policy != 'reference':
            self.head = ReviewHead()
            self.head.load_state_dict(torch.load(BEST, map_location='cpu', weights_only=True))
            self.head.cuda().eval()

    def predict(self, bgr):
        ev = self.net.evidence(bgr)
        if self.policy == 'reference':
            return ev[1]
        return refine(ev, confidence(self.head, inputs(bgr, ev)), self.policy)
