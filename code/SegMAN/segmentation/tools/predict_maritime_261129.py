"""Normal inference entry for the trained DINOv2 + SegMAN model; accepts BGR or a path."""
import argparse
import json
from pathlib import Path

import cv2
import mmcv
import numpy as np
import torch
from mmcv.parallel import collate, scatter
from mmcv.utils import import_modules_from_strings
from mmseg.apis import init_segmentor
from mmseg.apis.inference import LoadImage
from mmseg.datasets.pipelines import Compose
from mmseg.models.segmentors.scale_refine_20261127 import scale_evidence
from torch.nn import functional as F

from dino_maritime_261129 import CFG, EXPERT, PARENT, RUN, MaritimeExpert
from maritime_data_261129 import geometry, letterbox
from train_maritime_261129 import normalize


class MaritimeInference:
    def __init__(self, expert_path=EXPERT):
        config = mmcv.Config.fromfile(CFG)
        import_modules_from_strings(**config.custom_imports)
        self.base = init_segmentor(config, str(PARENT), device='cuda:0').eval()
        self.pipeline = Compose([LoadImage()] + self.base.cfg.data.test.pipeline[1:])
        self.expert = MaritimeExpert().load_tuned(expert_path).cuda().eval()

    def base_probs(self, bgr):
        data = self.pipeline(dict(img=bgr))
        batch = scatter(collate([data], samples_per_gpu=1), [torch.device('cuda:0')])[0]
        evidence = scale_evidence(self.base, batch['img'], batch['img_metas'])
        _, _, h, w = evidence.shape
        result = torch.empty((3,h,w),device='cuda')
        for y in range(0,h,64):
            strip = evidence[:,:,y:y+64].permute(2,3,0,1).reshape(-1,4,4).float()/255
            result[:,y:y+64] = self.base.pixel_fusion(strip).softmax(1).reshape(-1,w,3).permute(2,0,1)
        return result

    def view(self, rgb, height, width):
        h,w = rgb.shape[:2]
        rh,rw = geometry(h,w,height,width)
        fixed = letterbox(rgb,height,width,cv2.INTER_LINEAR,(124,116,104))
        x = torch.from_numpy(fixed.transpose(2,0,1).copy()).cuda()[None]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            logits = self.expert(normalize(x))
        return F.interpolate(logits[:,:,:rh,:rw],(h,w),mode='bilinear',align_corners=False)[0].softmax(0)

    def expert_probs(self, rgb):
        h,w = rgb.shape[:2]
        scene = self.view(rgb,546,812)
        # Four overlapping native-detail views, downweighted at interior crop edges.
        th,tw = max(1,round(.60*h)),max(1,round(.60*w))
        total = torch.zeros_like(scene)
        coverage = torch.zeros_like(scene[:1])
        yy = torch.hann_window(th+2,periodic=False,device='cuda')[1:-1].clamp_min(.10)
        xx = torch.hann_window(tw+2,periodic=False,device='cuda')[1:-1].clamp_min(.10)
        weight = yy[:,None]*xx[None,:]
        for y in sorted({0,h-th}):
            for x in sorted({0,w-tw}):
                dense = self.view(rgb[y:y+th,x:x+tw],392,588)
                total[:,y:y+th,x:x+tw] += dense*weight
                coverage[:,y:y+th,x:x+tw] += weight
        return .48*scene+.52*total/coverage

    @torch.inference_mode()
    def evidence(self, image):
        bgr = cv2.imread(str(image)) if isinstance(image,(str,Path)) else image
        if bgr is None or bgr.ndim != 3 or bgr.shape[2] != 3:
            raise ValueError('Input must be a readable BGR image or image filename')
        return self.base_probs(bgr), self.expert_probs(bgr[:,:,::-1])

    @staticmethod
    def mask(base, four, method):
        three = torch.stack([four[0]+four[3],four[1],four[2]])
        if method == 'parent':
            pred = base.argmax(0)
        elif method == 'expert':
            pred = three.argmax(0)
        elif method in {'balanced','conservative','rescue'}:
            alpha = .56 if method == 'balanced' else .38
            pred = base.lerp(three,alpha).argmax(0)
            if method == 'rescue':
                pred[(pred==1)&(four[3]>.69)&(base[1]>base[2])] = 0
        else:
            raise ValueError(method)
        return pred.to(torch.uint8).cpu().numpy()

    def predict(self, image, method):
        return self.mask(*self.evidence(image),method)


if __name__=='__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('image',type=Path)
    ap.add_argument('out',type=Path)
    args = ap.parse_args()
    method = json.loads((RUN/'decision_261129.json').read_text())['recommended']
    mask = MaritimeInference().predict(args.image,method)
    if not cv2.imwrite(str(args.out),mask):
        raise OSError(args.out)
