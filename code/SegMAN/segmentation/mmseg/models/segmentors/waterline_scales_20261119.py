import torch

from ..builder import SEGMENTORS
from .paired_maritime_20261118 import PairedMaritime20261118


@SEGMENTORS.register_module()
class WaterlineScales20261119(PairedMaritime20261118):
    """Use the training scale for water/sky and all scales for obstacles."""

    def aug_test(self, imgs, img_metas, rescale=True):
        if not rescale:
            raise ValueError('Multiple resolutions require rescale=True.')
        # First configured scale is the reference for background geometry.
        base = self.inference(imgs[0], img_metas[0], rescale=True)
        background = base[:, 1:].argmax(dim=1) + 1
        for img, meta in zip(imgs[1:], img_metas[1:]):
            base += self.inference(img, meta, rescale=True)
        obstacle = base[:, 0] >= base[:, 1:].amax(dim=1)
        return list(torch.where(obstacle, 0, background).cpu().numpy())
