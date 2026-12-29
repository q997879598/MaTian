"""Collect exact #19580 masks and compact same-image evidence for controlled comparisons."""
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from archive_native_261129 import fingerprint
from dino_maritime_261129 import ROOT
from maritime_data_261129 import group
from native_expert_261129 import RUN
from supported_zoom_261129 import supports
from water_zoom_261129 import WaterZoom, tile_evidence

DEST = Path('outputs/segman_review_261212')
CACHE = Path('/tmp/segman_review_261212')


class ReviewEvidence(WaterZoom):
    @torch.inference_mode()
    def evidence(self, image):
        bgr = cv2.imread(str(image)) if isinstance(image, (str,Path)) else image
        if bgr is None:
            raise OSError(image)
        anchor, coarse, fine, shape = self.net.evidence(bgr)
        base = anchor.lerp(coarse, .35)
        h, w = base.shape[1:]
        if bgr.shape[:2] != (h, w):
            bgr = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA)
        detail = tile_evidence(self.net.large, bgr)
        ev = (base, detail, shape)
        original = WaterZoom.mask(ev, 'submitted')
        proposal = WaterZoom.mask(ev, 'zoom60')
        signals = torch.stack((base[0], detail[1], anchor[0], coarse[0], fine[0], detail[2], base[1]))
        if tuple(signals.shape[1:]) != tuple(shape):
            signals = F.interpolate(signals[None], shape, mode='bilinear', align_corners=False)[0]
        old, dyn = signals[:2].float().cpu().numpy()
        growth, confirmed = supports(original, proposal, old, dyn)
        planes = signals.mul(255).round().clamp_(0, 255).byte().cpu().numpy()
        return np.concatenate((np.stack((original, confirmed, proposal, growth)), planes))


def frames():
    split = json.loads((RUN/'split_native_261129.json').read_text())
    calibration = split['fusion']
    if set(map(group, calibration)) & set(map(group, split['fit'] + split['probe'])):
        raise ValueError('Native calibration overlap')
    val = (ROOT/'val/image_list.txt').read_text().splitlines()
    assert len(val) == len(set(val)) == 198 and len(calibration) == 71
    return {'train':calibration, 'val':val}


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    DEST.mkdir(exist_ok=True, parents=True)
    manifest = json.loads((RUN/'supported_zoom_blind_manifest_261129.json').read_text())
    model = manifest['model']
    assert model['method'] == 'confirmed60'
    for f, sha in model['baseline']['weights'].items():
        if fingerprint(Path(f)) != sha:
            raise RuntimeError(f'Weight mismatch: {f}')
    for f, sha in model['source_sha256'].items():
        if fingerprint(Path('tools')/f) != sha:
            raise RuntimeError(f'Code mismatch: {f}')
    print('weights and reference source verified', flush=True)
    net = ReviewEvidence()
    for split, names in frames().items():
        folder = CACHE/split
        folder.mkdir(exist_ok=True, parents=True)
        begin = time.monotonic()
        for i, name in enumerate(names, 1):
            target = folder/(name+'.npz')
            if not target.exists():
                a = net.evidence(ROOT/split/'images'/(name+'.jpg'))
                with target.with_suffix('.partial').open('wb') as f:
                    np.savez(f, evidence=a)
                os.replace(target.with_suffix('.partial'),target)
            if i == 1 or i%10 == 0 or i == len(names):
                print(split, i, len(names), 'elapsed', round(time.monotonic()-begin,1), flush=True)


if __name__ == '__main__':
    main()
