"""RGB, baseline and candidate on the user's personal images at identical orientation and scale."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps
import torch

from dino_maritime_261129 import ROOT
from native_expert_261129 import RUN
from native_inference_261129 import NativeEnsemble
from predict_maritime_261129 import MaritimeInference
from preview_my_images_20261128 import PALETTE,text_style
from photo_overlay_261129 import photo_overlay
from train_maritime_261129 import write_json

SOURCE=Path('data/my_images')
RESAMPLE=getattr(Image,'Resampling',Image)


def panels(rgb,overlays,labels,name):
    raw=rgb.copy();raw.thumbnail((500,365),RESAMPLE.LANCZOS)
    w,h=raw.size
    font,_=text_style(17)
    page=Image.new('RGB',(max(450,(w+10)*(len(overlays)+1)+10),h+64),'white')
    draw=ImageDraw.Draw(page)
    draw.text((8,2),name,fill='#182c3b',font=font)
    for i,(overlay,label) in enumerate(zip([None,*overlays],['RGB',*labels])):
        im=raw if overlay is None else overlay.resize((w,h),RESAMPLE.LANCZOS)
        page.paste(im,(10+i*(w+10),54))
        draw.text((10+i*(w+10),28),label,fill='#203d52',font=font)
    return page


def anchor_predict(model,bgr):
    h,w=bgr.shape[:2]
    if max(h,w)>2800:
        scale=2800/max(h,w);bgr=cv2.resize(bgr,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_AREA)
    s,f=model.evidence(bgr)
    p=s.lerp(torch.stack((f[0]+f[3],f[1],f[2])),.56)
    if p.shape[1:]!=(h,w):
        p=torch.nn.functional.interpolate(p[None],(h,w),mode='bilinear',align_corners=False)[0]
    return p.argmax(0).byte().cpu().numpy()


def main():
    ap=argparse.ArgumentParser()
    opt=ap.add_mutually_exclusive_group()
    opt.add_argument('--anchor-only',action='store_true')
    opt.add_argument('--pilot',action='store_true')
    args=ap.parse_args()
    cv2.setNumThreads(1);torch.set_num_threads(2)
    strength=1.
    if args.anchor_only:
        model=MaritimeInference();kind='anchor';alpha=0.
    elif args.pilot:
        ck=torch.load(RUN/'resume_native_261129.pth',map_location='cpu')
        step=ck['step']
        model=NativeEnsemble(head_state=ck['ema']);del ck
        kind=f'pilot_step{step}';alpha=.55
    else:
        model=NativeEnsemble();kind='native'
        choice=json.loads((RUN/'decision_native_261129.json').read_text())
        alpha=choice['candidate_alpha'];strength=choice['refinement_strength']
    folder=RUN/f'myimages_{kind}_261129';folder.mkdir(parents=True,exist_ok=True)
    files=sorted(p for p in SOURCE.rglob('*') if p.suffix.lower() in ('.jpg','.jpeg','.png') and p.is_file())
    if args.pilot:
        files=[p for p in files if p.name in {'0001_clear.jpg','0001_fog.jpg','0003_fog.jpg','old_0474_fog.jpg','IMG_20250915_121607.jpg','IMG_20250323_174047.jpg'}]
    if not files:raise ValueError('No my_images found')
    records=[];pages=[]
    for i,p in enumerate(files,1):
        rel=p.relative_to(SOURCE)
        with Image.open(p) as im:rgb=ImageOps.exif_transpose(im).convert('RGB')
        bgr=np.asarray(rgb)[:,:,::-1].copy()
        if args.anchor_only:
            masks=[anchor_predict(model,bgr)];labels=['SegMAN + DINOv2-B']
        else:
            ev=model.evidence(bgr)
            masks=[model.mask(ev,0.),model.mask(ev,alpha,strength=strength)]
            labels=['SegMAN + DINOv2-B',f'Native detail | step {step}' if args.pilot else 'Native detail candidate']
        mask=masks[-1]
        assert mask.shape==bgr.shape[:2] and mask.min()>=0 and mask.max()<=2
        key=(rel.parent/(rel.name+'.png')).as_posix()
        mp=folder/'masks'/key;mp.parent.mkdir(parents=True,exist_ok=True)
        pal=Image.fromarray(mask,mode='P');pal.putpalette(PALETTE);pal.save(mp)
        with Image.open(mp) as stored:assert np.array_equal(np.asarray(stored),mask)
        overlays=[photo_overlay(rgb,m) for m in masks]
        op=folder/'overlays'/(rel.as_posix()+'.overlay.jpg')
        op.parent.mkdir(parents=True,exist_ok=True)
        overlays[-1].save(op,quality=96,subsampling=0)
        frame=panels(rgb,overlays,labels,rel.as_posix())
        cp=folder/'comparisons'/(key+'.jpg');cp.parent.mkdir(parents=True,exist_ok=True)
        frame.save(cp,quality=90);pages.append(cp)
        records.append(dict(image=rel.as_posix(),width=rgb.width,height=rgb.height,mask=mp.relative_to(folder).as_posix(),overlay=op.relative_to(folder).as_posix(),
                            comparison=cp.relative_to(folder).as_posix(),class_pixels=np.bincount(mask.ravel(),minlength=3).tolist()))
        print(kind,i,len(files),rel.as_posix(),flush=True)
    pdf=folder/f'myimages_{kind}_261129.pdf'
    pages_rgb=[Image.open(p).convert('RGB') for p in pages]
    try:pages_rgb[0].save(pdf,save_all=True,append_images=pages_rgb[1:],resolution=120,quality=90)
    finally:
        for p in pages_rgb:p.close()
    write_json(folder/'manifest_261129.json',dict(mode=kind,alpha=alpha,refinement_strength=strength,images=records,labelled=False))
    dest=RUN/f'myimages_{kind}_261129.zip';tmp=dest.with_suffix('.partial')
    with ZipFile(tmp,'w',ZIP_DEFLATED,compresslevel=1) as z:
        for p in sorted(folder.rglob('*')):
            if p.is_file():z.write(p,p.relative_to(folder))
    with ZipFile(tmp) as z:assert z.testzip() is None and len(z.namelist())==3*len(records)+2
    os.replace(tmp,dest)
    if args.pilot:
        write_json(RUN/'preview_pilot_261129.json',dict(step=step,images=len(records),alpha=alpha,zip=str(dest),pdf=str(pdf)))
    print('gallery verified',dest,len(records),flush=True)


if __name__=='__main__':
    main()
