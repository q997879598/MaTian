import torch
from torch import nn
from torch.nn import functional as F

from ..builder import HEADS
from .segman_decoder import SegMANDecoder


@HEADS.register_module()
class MaritimeDetailHead20261118(SegMANDecoder):
    """Refine coarse logits with directional C1 details selected by scene context."""

    def __init__(self, detail_channels=32, **kwargs):
        super().__init__(**kwargs)
        self.detail = nn.Sequential(
            nn.Conv2d(self.in_channels[0], detail_channels, 1, bias=False),
            nn.GroupNorm(8, detail_channels), nn.GELU())
        self.horizontal = nn.Conv2d(detail_channels, detail_channels, (1, 9),
                                    padding=(0, 4), groups=detail_channels)
        self.vertical = nn.Conv2d(detail_channels, detail_channels, (9, 1),
                                  padding=(4, 0), groups=detail_channels)
        self.gate = nn.Conv2d(self.embed_dim, 2, 1)
        self.correction = nn.Conv2d(detail_channels, self.num_classes, 1)
        # Begin at the unrefined logits. Both directional branches learn once
        # the residual projection moves away from zero.
        nn.init.zeros_(self.correction.weight)
        nn.init.zeros_(self.correction.bias)

    def forward(self, inputs):
        features = self._transform_inputs(inputs)
        fused, c2, c3, c4 = self.forward_mlp_decoder(features)
        semantic = self.forward_winssm(fused, c2, c3, c4)
        detail = self.detail(features[0])
        size = detail.shape[-2:]
        coarse = F.interpolate(self.cls_seg(semantic), size, mode='bilinear',
                               align_corners=False)
        gates = F.interpolate(self.gate(semantic), size, mode='bilinear',
                              align_corners=False).sigmoid()
        residual = (gates[:, :1] * self.horizontal(detail)
                    + gates[:, 1:] * self.vertical(detail))
        return coarse + self.correction(residual)
