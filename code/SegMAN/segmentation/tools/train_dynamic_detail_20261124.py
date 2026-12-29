"""Train a specialist decoder on native-detail LaRS crops, including paired MaSTr fog."""
import argparse
import csv
import hashlib
import json
import random
import time
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import mmcv
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
from mmcv.utils import import_modules_from_strings
from mmseg.apis import init_segmentor

OUT=Path('outputs/segman_b_dynamic_detail_20261124')
ROOT=Path('data/LaRS_20261119')
CFG='local_configs/segman/base/segman_b_dynamic_detail_20261124.py'
PARENT='outputs/segman_b_region_fusion_20261120/SegMAN_B_region_20261120.pth'
SEED=20261124
MEAN=np.array([123.675,116.28,103.53],np.float32)
STD=np.array([58.395,57.12,57.375],np.float32)


def load_model(weights):
    cfg=mmcv.Config.fromfile(CFG)
    import_modules_from_strings(**cfg.custom_imports)
    return init_segmentor(cfg,str(weights))


def save_atomic(data,path):
    tmp=path.with_suffix('.partial')
    torch.save(data,tmp)
    tmp.replace(path)


def holdout(name):
    seq=name.rsplit('_',1)[0]
    return int.from_bytes(hashlib.sha256(seq.encode()).digest()[:4],'big')%8==0


class TrainingCrops(Dataset):
    def __init__(self,count):
        self.count=count
        root=ROOT/'train'
        anns=json.loads((root/'panoptic_annotations.json').read_text())
        self.things={r['id'] for r in anns['categories'] if r['isthing']}
        self.records={Path(a['file_name']).stem:a['segments_info'] for a in anns['annotations']}
        flags=json.loads((root/'image_annotations.json').read_text())['annotations']
        self.is_fog={Path(a['file_name']).stem for a in flags if a['labels']['special']['fog']}
        self.fit=sorted(n for n in self.records if not holdout(n))
        self.cal=sorted(n for n in self.records if holdout(n))
        self.objects={n:[s for s in self.records[n] if s['category_id'] in self.things and
                         not s.get('iscrowd') and s['area']>0] for n in self.fit}
        self.positive=[n for n in self.fit if self.objects[n]]
        self.fog_positive=sorted(self.is_fog.intersection(self.positive))
        with Path('data/MaTianTrain/manifest_20261120.csv').open() as f:
            self.fog_paths={Path(a['image']).stem:Path(a['fog']) for a in csv.DictReader(f)
                            if a['source']=='LaRS' and a['fog']}
        assert self.positive and self.fog_positive and self.fog_paths

    def __len__(self):
        return self.count

    def __getitem__(self,index):
        rng=np.random.default_rng(SEED+index)
        positive=rng.random()<.70
        pool=self.fit
        if positive:
            pool=self.fog_positive if rng.random()<.25 else self.positive
        n=pool[rng.integers(len(pool))]
        root=ROOT/'train'
        path=root/'images'/(n+'.jpg')
        with Image.open(path) as src:
            w,h=src.size
        use_fog=n in self.fog_paths and rng.random()<.5
        image=cv2.imread(str(self.fog_paths[n] if use_fog else path))
        if image is None: raise IOError(str(path))
        # Registered fog images can have a different sampling grid.
        if image.shape[:2]!=(h,w):
            image=cv2.resize(image,(w,h),interpolation=cv2.INTER_LINEAR)
        ph,pw=384,512
        scale=rng.uniform(.75,1.6)
        sw,sh=min(w,round(pw/scale)),min(h,round(ph/scale))
        x=rng.uniform(0,max(1,w-sw))
        y=rng.uniform(0,max(1,h-sh))
        if positive:
            obj=self.objects[n]
            weights=np.array([1/max(s['area'],16)**.35 for s in obj])
            s=obj[rng.choice(len(obj),p=weights/weights.sum())]
            bx,by,bw,bh=s['bbox']
            x=np.clip(bx+bw/2-rng.uniform(.2,.8)*sw,0,w-sw)
            y=np.clip(by+bh/2-rng.uniform(.2,.8)*sh,0,h-sh)
        x,y=int(x),int(y)
        box=(x,y,x+sw,y+sh)
        with Image.open(root/'panoptic_masks'/(n+'.png')) as mask:
            rgb=np.asarray(mask.crop(box).convert('RGB'),dtype=np.int32)
        ids=rgb[:,:,0]+256*rgb[:,:,1]+65536*rgb[:,:,2]
        # RGB segment IDs encode the category in the low byte on LaRS;
        # use the image annotation to resolve all instances and void pixels.
        lut={s['id']:(255 if s.get('iscrowd') and s['category_id'] in self.things
                      else int(s['category_id'] in self.things)) for s in self.records[n]}
        vals,inv=np.unique(ids,return_inverse=True)
        target=np.array([lut.get(int(v),255) for v in vals],np.uint8)[inv].reshape(sh,sw)
        crop=image[y:y+sh,x:x+sw,::-1]
        crop=cv2.resize(crop,(pw,ph),interpolation=cv2.INTER_AREA if sw>pw else cv2.INTER_LINEAR)
        target=cv2.resize(target,(pw,ph),interpolation=cv2.INTER_NEAREST)
        if rng.random()<.5:
            crop=crop[:,::-1]
            target=target[:,::-1].copy()
        return torch.from_numpy(((crop-MEAN)/STD).transpose(2,0,1).copy()),torch.from_numpy(target)


def loss_fn(logits,gt):
    logits=logits[:,0]
    valid=gt!=255
    target=(gt==1).float()
    bce=F.binary_cross_entropy_with_logits(logits,target,reduction='none')
    p=logits.sigmoid()
    pt=torch.where(target.bool(),p,1-p)
    focal=(bce*(1-pt).square()*torch.where(target.bool(),4.,1.)*valid).sum()/valid.sum().clamp_min(1)
    positive=target.flatten(1).sum(1)>0
    dice=1-(2*(p*target).flatten(1).sum(1)+1)/((p*valid+target).flatten(1).sum(1)+1)
    return focal+(dice*positive).sum()/positive.sum().clamp_min(1)*.35


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--steps',type=int,default=1200)
    ap.add_argument('--batch',type=int,default=4)
    args=ap.parse_args()
    OUT.mkdir(exist_ok=True)
    cv2.setNumThreads(0)
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    ds=TrainingCrops(args.steps*args.batch)
    splits=dict(fit=ds.fit,calibration_pool=ds.cal,real_fog_positive_frames=len(ds.fog_positive),
                fit_paired_fog_frames=len(set(ds.fit)&set(ds.fog_paths)))
    (OUT/'split_20261124.json').write_text(json.dumps(splits))
    print('fit, calibration pool, real fog positive, paired fog:',len(ds.fit),len(ds.cal),
          len(ds.fog_positive),splits['fit_paired_fog_frames'],flush=True)
    model=load_model(PARENT)
    model.requires_grad_(False).eval()
    head=model.dynamic_head
    head.requires_grad_(True).train()
    opt=torch.optim.AdamW(head.parameters(),lr=.00065,weight_decay=.01)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.steps,eta_min=.00006)
    path=OUT/'resume_20261124.pth'
    start=0
    if path.exists():
        ck=torch.load(path,map_location='cpu')
        assert ck['args']==vars(args)
        head.load_state_dict(ck['head']);opt.load_state_dict(ck['opt']);sch.load_state_dict(ck['sch'])
        start=ck['step']
    loader=DataLoader(torch.utils.data.Subset(ds,range(start*args.batch,len(ds))),batch_size=args.batch,
                      num_workers=4,pin_memory=True,prefetch_factor=2)
    print('start',datetime.now(), 'steps',args.steps,'batch',args.batch,flush=True)
    tic=time.monotonic()
    for step,(images,gt) in enumerate(loader,start+1):
        images=images.cuda(non_blocking=True);gt=gt.cuda(non_blocking=True)
        opt.zero_grad(set_to_none=True)
        logits=model.tile_logits(images)
        loss=loss_fn(logits,gt)
        if not torch.isfinite(loss): raise ValueError('nonfinite training loss')
        loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),5.)
        opt.step();sch.step()
        if step in (1,10) or step%50==0:
            speed=(time.monotonic()-tic)/(step-start)
            print(datetime.now().isoformat(timespec='seconds'),f'step={step}/{args.steps}',
                  f'loss={loss.item():.5f} pospix={(gt==1).sum().item()} sec/step={speed:.3f}',
                  'ETA', (datetime.now()+timedelta(seconds=speed*(args.steps-step))).isoformat(timespec='seconds'),flush=True)
        if step%200==0 or step==args.steps:
            save_atomic(dict(head=head.state_dict(),opt=opt.state_dict(),sch=sch.state_dict(),step=step,args=vars(args)),path)
    save_atomic(dict(state_dict=model.state_dict(),meta=dict(CLASSES=model.CLASSES,PALETTE=model.PALETTE)),
                OUT/'trained_20261124.pth')
    print('training complete',datetime.now(),flush=True)


if __name__=='__main__':
    main()
