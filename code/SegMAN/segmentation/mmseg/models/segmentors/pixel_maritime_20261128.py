"""Deploy the trained pixel-fusion ablation without computing the region verifier."""
from ..builder import SEGMENTORS
from .joint_maritime_20261124 import JointMaritime20261124
from .scale_refine_20261127 import PixelFusion, ScaleRefine20261127, scale_evidence


@SEGMENTORS.register_module()
class PixelMaritime20261128(JointMaritime20261124):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.pixel_fusion = PixelFusion()

    def aug_test(self, imgs, img_metas, rescale=True):
        if len(imgs)!=4 or not rescale:
            raise ValueError('Use the four configured unflipped views and original-size output.')
        q=scale_evidence(self,imgs,img_metas)
        masks=ScaleRefine20261127.pixel_masks(self,q,[1.])
        return [masks[1.]]
