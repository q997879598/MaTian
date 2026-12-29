"""Segment one photograph using the strongest locally validated operating point."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageOps
import torch

from native_expert_261129 import RUN
from native_inference_261129 import NativeEnsemble
from predict_maritime_261129 import MaritimeInference
from preview_my_images_20261128 import PALETTE
from photo_overlay_261129 import DEFAULT_OPACITY,photo_overlay
from preview_native_261129 import anchor_predict


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('image',type=Path)
    ap.add_argument('mask',type=Path,help='PNG class mask: 0 obstacle, 1 water, 2 sky')
    ap.add_argument('--overlay',type=Path,help='Photographic overlay output; defaults to MASK_overlay.jpg')
    ap.add_argument('--opacity',type=float,default=DEFAULT_OPACITY,help='Overlay tint strength, 0 to 1')
    ap.add_argument('--candidate',action='store_true',help='Use the evaluated long-training candidate even if the anchor was retained')
    args=ap.parse_args()
    if args.mask.suffix.lower()!='.png':ap.error('The class mask output must use .png')
    if not 0<=args.opacity<=1:ap.error('Opacity must be between 0 and 1')
    overlay_path=args.overlay or args.mask.with_name(args.mask.stem+'_overlay.jpg')
    outputs=[args.mask,overlay_path]
    if len({p.resolve() for p in [args.image,*outputs]})!=len(outputs)+1:ap.error('Input and output paths must be different')
    cv2.setNumThreads(1);torch.set_num_threads(2)
    with Image.open(args.image) as im:rgb=ImageOps.exif_transpose(im).convert('RGB')
    bgr=np.array(rgb)[:,:,::-1].copy()
    decision=RUN/'decision_native_261129.json'
    if args.candidate and not decision.exists():ap.error('Candidate selection has not finished')
    settings=json.loads(decision.read_text()) if decision.exists() else {}
    alpha=settings.get('candidate_alpha' if args.candidate else 'recommended_alpha',0.)
    if alpha:
        model=NativeEnsemble()
        mask=model.predict(bgr,alpha,settings['refinement_strength'])
    else:
        mask=anchor_predict(MaritimeInference(),bgr)
    if mask.shape!=bgr.shape[:2] or mask.max()>2:raise ValueError('Invalid prediction')
    for p in outputs:p.parent.mkdir(parents=True,exist_ok=True)
    indexed=Image.fromarray(mask,mode='P');indexed.putpalette(PALETTE);indexed.save(args.mask)
    overlay=photo_overlay(rgb,mask,args.opacity)
    options={'quality':96,'subsampling':0} if overlay_path.suffix.lower() in ('.jpg','.jpeg') else {}
    overlay.save(overlay_path,**options)
    print('native hybrid' if alpha else 'validated SegMAN + DINOv2-B',overlay_path,rgb.size,flush=True)


if __name__=='__main__':main()
