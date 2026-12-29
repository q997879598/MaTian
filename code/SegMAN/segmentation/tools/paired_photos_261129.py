"""Measure clear/fog mask consistency only for aligned photograph pairs in my_images."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image,ImageOps

from native_expert_261129 import RUN
from train_maritime_261129 import write_json


def gray(p):
    with Image.open(p) as im:return np.asarray(ImageOps.exif_transpose(im).convert('L'),dtype=np.float32)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('kind',choices=['native','anchor']);args=ap.parse_args()
    gallery=RUN/f'myimages_{args.kind}_261129'
    obj=json.loads((gallery/'manifest_261129.json').read_text())
    images={r['image']:r for r in obj['images']}
    rows=[];total=np.zeros((3,3),dtype='int64')
    for clear,r in sorted(images.items()):
        if '_clear.' not in clear:continue
        fog=clear.replace('_clear.','_fog.')
        if fog not in images:continue
        a,b=[gray(Path('data/my_images')/n) for n in (clear,fog)]
        if a.shape!=b.shape:
            rows.append(dict(clear=clear,fog=fog,aligned=False));continue
        hann=cv2.createHanningWindow((a.shape[1],a.shape[0]),cv2.CV_32F)
        shift,response=cv2.phaseCorrelate(a,b,hann)
        good=max(map(abs,shift))<=2 and response>=.20
        row=dict(clear=clear,fog=fog,shift_px=shift,response=response,aligned=good)
        if good:
            masks=[np.asarray(Image.open(gallery/images[n]['mask']),dtype=np.int64) for n in (clear,fog)]
            cm=np.bincount((masks[0]*3+masks[1]).ravel(),minlength=9).reshape(3,3)
            row['semantic_agreement']=float(100*cm.trace()/cm.sum())
            den=cm[0].sum()+cm[:,0].sum()-cm[0,0]
            row['obstacle_agreement_IoU']=float(100*cm[0,0]/den) if den else None
            total+=cm
        rows.append(row)
    result=dict(kind=args.kind,bookkeeping='same-scene appearance stability only; no ground-truth accuracy',
                listed_pairs=len(rows),aligned_pairs=sum(r['aligned'] for r in rows),rows=rows)
    if total.sum():
        result['overall_semantic_agreement']=float(100*total.trace()/total.sum())
        union=total.sum(0)+total.sum(1)-total.diagonal()
        result['class_agreement_IoU']=[float(100*t/d) if d else None for t,d in zip(total.diagonal(),union)]
    write_json(RUN/f'photo_pairs_{args.kind}_261129.json',result)
    from photo_evidence_261129 import qualify
    if (RUN/'myimages_training_overlap_261129.json').exists():
        qualify(args.kind)
    print('pair stability',args.kind,result['aligned_pairs'],result.get('overall_semantic_agreement'),flush=True)


if __name__=='__main__':main()
