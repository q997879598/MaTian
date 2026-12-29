import torch
import torch.nn.functional as F

from ..builder import HEADS
from .maritime_detail_20261118 import MaritimeDetailHead20261118


def water_below_probability(logits):
    """Marginal probability that a pixel is below a visible-background transition.

    There are H+1 candidate heights, including no visible sky or no visible water.
    Obstacle probability attenuates the evidence contributed by occluded rows.
    """
    p = logits.float().softmax(dim=1)
    evidence = p[:, 2:3] - p[:, 1:2]
    evidence = F.avg_pool2d(F.pad(evidence, (4, 4, 0, 0), mode='replicate'), (1, 9), stride=1)
    scores = F.pad(evidence.cumsum(dim=2), (0, 0, 1, 0))
    return (3.0 * scores).softmax(dim=2).cumsum(dim=2)[:, :, :-1]


@HEADS.register_module()
class WaterlineHead20261119(MaritimeDetailHead20261118):
    """Three-class decoder with an occlusion-aware column ordering prior."""

    def __init__(self, order_weight=0.12, use_order=True, **kwargs):
        super().__init__(**kwargs)
        self.order_weight = order_weight
        self.use_order = use_order

    def losses(self, seg_logit, seg_label):
        losses = super().losses(seg_logit, seg_label)
        if self.order_weight:
            target = F.interpolate(seg_label.float(), seg_logit.shape[-2:], mode='nearest')[:, 0]
            below = water_below_probability(seg_logit)[:, 0].clamp(1e-5, 1 - 1e-5)
            # Supervise only the visible sky and water. Occluded and void pixels
            # carry no assumption about the physical location of the horizon.
            water, sky = target == 1, target == 2
            loss = -(below.log() * water + torch.log1p(-below) * sky).sum()
            losses['loss_order'] = self.order_weight * loss / (water | sky).sum().clamp_min(1)
        return losses

    def forward(self, inputs):
        logits = super().forward(inputs)
        if self.training or not self.use_order:
            return logits
        below = water_below_probability(logits)[:, 0]
        obstacle, water, sky = logits.unbind(dim=1)
        swap = ((below > .98) & (sky > water)) | ((below < .02) & (water > sky))
        # Relabel only background evidence. The obstacle logit and the larger
        # background logit are identical before and after the swap on this grid.
        return torch.stack((obstacle, torch.where(swap, sky, water),
                            torch.where(swap, water, sky)), dim=1)
