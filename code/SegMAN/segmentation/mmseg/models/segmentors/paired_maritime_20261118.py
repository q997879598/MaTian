import torch
from torch.nn import functional as F

from ..builder import SEGMENTORS
from .encoder_decoder import EncoderDecoder


@SEGMENTORS.register_module()
class PairedMaritime20261118(EncoderDecoder):
    """Joint supervised clear/fog batch; single RGB image at inference."""

    def __init__(self, consistency_weight=0.15, confidence=0.8, **kwargs):
        super().__init__(**kwargs)
        self.consistency_weight = consistency_weight
        self.confidence = confidence

    def forward_train(self, img, img_metas, gt_semantic_seg):
        clear, fog = img.split(3, dim=1)
        features = self.extract_feat(torch.cat((clear, fog)))
        logits = self.decode_head(features)
        losses = self.decode_head.losses(logits, gt_semantic_seg.repeat(2, 1, 1, 1))
        if self.consistency_weight:
            clear_logits, fog_logits = F.interpolate(
                logits.float(), gt_semantic_seg.shape[-2:], mode='bilinear',
                align_corners=False).chunk(2)
            teacher = clear_logits.detach().softmax(dim=1)
            confidence, prediction = teacher.max(dim=1)
            target = gt_semantic_seg[:, 0]
            trusted = (prediction == target) & (confidence >= self.confidence)
            divergence = F.kl_div(fog_logits.log_softmax(dim=1), teacher,
                                  reduction='none').sum(dim=1)
            # Average within each represented class before averaging classes.
            # Otherwise sky and water dominate consistency on foggy scenes.
            regional = []
            present = []
            for class_id in range(self.num_classes):
                mask = trusted & (target == class_id)
                count = mask.sum()
                regional.append((divergence * mask).sum() / count.clamp_min(1))
                present.append(count > 0)
            losses['loss_pair'] = (self.consistency_weight * torch.stack(regional).sum()
                                   / torch.stack(present).sum().clamp_min(1))
            losses['trusted_fraction'] = trusted.sum() / (target != 255).sum().clamp_min(1)
        return losses
