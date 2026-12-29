"""Full scene and overlapping detail inference; same predictor for evaluation and photographs."""
from pathlib import Path
import cv2
import numpy as np
import torch
from torch.nn import functional as F

from maritime_data_261129 import geometry,letterbox
from native_expert_261129 import BEST, NativeExpert
from predict_maritime_261129 import MaritimeInference
from train_maritime_261129 import normalize


@torch.inference_mode()
def view(model,rgb,height,width):
    h,w=rgb.shape[:2]
    rh,rw=geometry(h,w,height,width)
    fixed=letterbox(rgb,height,width,cv2.INTER_LINEAR,(124,116,104))
    x=torch.from_numpy(fixed.transpose(2,0,1).copy()).cuda()[None]
    with torch.autocast('cuda',dtype=torch.bfloat16):
        coarse,fine,_=model(normalize(x))
    logits=torch.cat([coarse,fine],0)[:,:,:rh,:rw]
    return F.interpolate(logits,(h,w),mode='bilinear',align_corners=False).softmax(1)


@torch.inference_mode()
def native_views(model,rgb):
    h,w=rgb.shape[:2]
    scene=view(model,rgb,644,966)
    th,tw=max(1,round(.58*h)),max(1,round(.58*w))
    total=torch.zeros_like(scene)
    coverage=torch.zeros((h,w),device='cuda')
    yy=torch.hann_window(th+2,periodic=False,device='cuda')[1:-1].clamp_min(.12)
    xx=torch.hann_window(tw+2,periodic=False,device='cuda')[1:-1].clamp_min(.12)
    weight=yy[:,None]*xx[None,:]
    for y in sorted({0,h-th}):
        for x in sorted({0,w-tw}):
            pred=view(model,rgb[y:y+th,x:x+tw],560,840)
            total[:,:,y:y+th,x:x+tw]+=pred*weight
            coverage[y:y+th,x:x+tw]+=weight
    return .45*scene+.55*total/coverage


def merge4(prob):
    return torch.stack((prob[0]+prob[3],prob[1],prob[2]))


class NativeEnsemble:
    def __init__(self,head_state=None):
        self.old=MaritimeInference()
        self.large=NativeExpert().initialize()
        if head_state is None:
            head_state=torch.load(BEST,map_location='cpu',weights_only=True)
        self.large.head.load_state_dict(head_state)
        self.large.cuda().eval()

    @torch.inference_mode()
    def evidence(self,image):
        bgr=cv2.imread(str(image)) if isinstance(image,(str,Path)) else image
        if bgr is None:raise OSError('Unreadable input image')
        size=bgr.shape[:2]
        # Very large photographs use the same aspect-preserving cap for both models.
        if max(size)>2800:
            ratio=2800/max(size)
            bgr=cv2.resize(bgr,(max(1,round(size[1]*ratio)),max(1,round(size[0]*ratio))),interpolation=cv2.INTER_AREA)
        segman,base=self.old.evidence(bgr)
        anchor=segman.lerp(merge4(base),.56)
        coarse,fine=native_views(self.large,bgr[:,:,::-1])
        return anchor,merge4(coarse),merge4(fine),size

    @staticmethod
    def mask(evidence,alpha,coarse=False,strength=1.):
        anchor,low,high,size=evidence
        corrected=low if coarse else (high if strength==1. else low.lerp(high,strength))
        probs=anchor.lerp(corrected,alpha)
        if tuple(probs.shape[1:])!=tuple(size):
            probs=F.interpolate(probs[None],size,mode='bilinear',align_corners=False)[0]
        return probs.argmax(0).byte().cpu().numpy()

    def predict(self,bgr,alpha,strength=1.):
        return self.mask(self.evidence(bgr),alpha,strength=strength)
