"""Paired-budget end-to-end training of stock SegMAN and the four-class maritime model."""
import argparse
import csv
from datetime import datetime,timedelta
import json
import math
from pathlib import Path
import time

import cv2
import mmcv
import numpy as np
from PIL import Image
import torch
from mmcv.utils import import_modules_from_strings
from mmseg.apis import inference_segmentor,init_segmentor
from torch.nn import functional as F
from torch.utils.data import DataLoader,Subset
from train_dynamic_detail_20261124 import TrainingCrops, MEAN, STD, ROOT, SEED, save_atomic
from eval_dynamic_detail_20261124 import calibration_sample,evaluator,fog_names

RUN=Path('outputs/segman_b_joint_maritime_20261124')
CONFIG='local_configs/segman/base/segman_b_joint_maritime_20261124.py'
INIT='outputs/segman_b_matian_control_20261120/best_mIoU_iter_1200.pth'
SIZE=(704,512)


class MaritimeScenes(TrainingCrops):
    def __init__(self,count):
        super().__init__(count)
        with Path('data/MaTianTrain/manifest_20261120.csv').open() as f:
            self.ade=[r['id'] for r in csv.DictReader(f) if r['source']=='ADE20K']
        self.fog=sorted(set(self.fit)&self.is_fog)

    def __getitem__(self,index):
        rng=np.random.default_rng(SEED+index)
        kind=rng.random()
        ade=kind<.12
        positive=.12<=kind<.47
        pool=(self.ade if ade else self.positive if positive else
              self.fog if kind<.62 else self.fit)
        n=pool[rng.integers(len(pool))]
        root=ROOT/'train'
        if ade:
            img_path=Path('data/MaTianTrain/images')/(n+'.jpg')
            sem_path=Path('data/MaTianTrain/masks')/(n+'.png')
        else:
            use_fog=n in self.fog_paths and rng.random()<.5
            img_path=self.fog_paths[n] if use_fog else root/'images'/(n+'.jpg')
            sem_path=root/'semantic_masks'/(n+'.png')
        image=cv2.imread(str(img_path))
        sem=np.array(Image.open(sem_path))
        h,w=sem.shape
        if image.shape[:2]!=(h,w):
            image=cv2.resize(image,(w,h),interpolation=cv2.INTER_LINEAR)
        tw,th=SIZE
        whole=(not positive and rng.random()<.70)
        x,y,sw,sh=0,0,w,h
        if not whole:
            zoom=rng.uniform(.75,1.65)
            sw=min(w,round(tw/zoom));sh=min(h,round(th/zoom))
            x=int(rng.integers(w-sw+1));y=int(rng.integers(h-sh+1))
            if positive:
                objs=self.objects[n]
                weights=np.array([max(o['area'],16)**(-.4) for o in objs])
                ob=objs[rng.choice(len(objs),p=weights/weights.sum())]
                bx,by,bw,bh=ob['bbox']
                x=int(np.clip(bx+bw/2-rng.uniform(.15,.85)*sw,0,w-sw))
                y=int(np.clip(by+bh/2-rng.uniform(.15,.85)*sh,0,h-sh))
        # Fit without distortion, using exactly the same spatial transform for all labels.
        ratio=min(tw/sw,th/sh)
        size=(max(1,round(sw*ratio)),max(1,round(sh*ratio)))
        rw,rh=size
        def label_view(a):
            return cv2.resize(a,size,interpolation=cv2.INTER_NEAREST)
        crop=image[y:y+sh,x:x+sw,::-1]
        crop=cv2.resize(crop,size,interpolation=cv2.INTER_AREA if ratio<1 else cv2.INTER_LINEAR)
        sy=label_view(sem[y:y+sh,x:x+sw])
        dy=np.full((rh,rw),255,np.uint8)
        if not ade:
            with Image.open(root/'panoptic_masks'/(n+'.png')) as pm:
                rgb=np.asarray(pm.crop((x,y,x+sw,y+sh)).convert('RGB'),np.int32)
            ids=rgb[:,:,0]+256*rgb[:,:,1]+65536*rgb[:,:,2]
            vals,inv=np.unique(ids,return_inverse=True)
            mapping={o['id']:(255 if o.get('iscrowd') and o['category_id'] in self.things
                              else int(o['category_id'] in self.things)) for o in self.records[n]}
            dy=label_view(np.array([mapping.get(int(v),255) for v in vals],np.uint8)[inv].reshape(sh,sw))
            dy[sy==255]=255
        if rng.random()<.5:
            crop=crop[:,::-1];sy=sy[:,::-1];dy=dy[:,::-1]
        img=np.zeros((th,tw,3),np.float32)
        target=np.full((2,th,tw),255,np.uint8)
        img[:rh,:rw]=(crop-MEAN)/STD
        target[0,:rh,:rw]=sy;target[1,:rh,:rw]=dy
        return torch.from_numpy(img.transpose(2,0,1).copy()),torch.from_numpy(target)


def model_cfg(variant):
    cfg=mmcv.Config.fromfile(CONFIG)
    if variant=='control':
        base=mmcv.Config.fromfile('local_configs/segman/base/segman_b_lars_base_20261119.py')
        cfg.model=base.model
        cfg.custom_imports=base.custom_imports
    import_modules_from_strings(**cfg.custom_imports)
    return cfg


def compute_loss(model,img,target,joint):
    feat=model.extract_feat(img)
    sem=target[:,0].long()
    dyn=target[:,1].long()
    size=sem.shape[-2:]
    fine=None
    if joint:
        fine=F.interpolate(model.decode_head.four_logits(feat),size,mode='bilinear',align_corners=False)
        logits=model.decode_head.merge(fine)
    else:
        logits=F.interpolate(model.decode_head(feat),size,mode='bilinear',align_corners=False)
    ce=F.cross_entropy(logits,sem,ignore_index=255,reduction='none')
    weight=(sem!=255).float()*(1+2*(dyn==1).float())
    loss=(ce*weight).sum()/weight.sum().clamp_min(1)
    if joint:
        # Marginal semantic CE above includes the partially labelled ADE data.
        # Conditional subtype CE plus dynamic-mask Dice provide instance supervision on LaRS.
        obstacle=(sem==0)&(dyn!=255)
        cond=F.cross_entropy(fine[:,[0,3]],dyn,ignore_index=255,reduction='none')
        weights=obstacle.float()*(1+3*(dyn==1).float())
        loss=loss+.55*(weights*cond).sum()/weights.sum().clamp_min(1)
        prob=fine.softmax(1)[:,3]
        pos=(dyn==1).float()
        dice=1-(2*(prob*pos).sum((1,2))+1)/((prob*(dyn!=255)+pos).sum((1,2))+1)
        present=pos.sum((1,2))>0
        loss=loss+.25*(present*dice).sum()/present.sum().clamp_min(1)
    return loss


@torch.no_grad()
def assess(model,root,names):
    engine=evaluator(root)
    model.eval()
    for n in names:
        pred=inference_segmentor(model,str(root/'images'/(n+'.jpg')))[0].astype('uint8')
        sem=np.array(Image.open(root/'semantic_masks'/(n+'.png')))
        pan=np.array(Image.open(root/'panoptic_masks'/(n+'.png')).convert('RGB'))
        engine.evaluate_image(pred,sem,pan,engine.annotations[n],n)
    d=engine.iou.summary()
    d.update(engine.maritime_metrics.summary())
    d['Q']=d['F1']*d['mIoU']/100
    return d


def train(variant,args):
    out=RUN/variant
    out.mkdir(exist_ok=True,parents=True)
    done=out/'complete_20261124.json'
    if done.exists():return
    torch.manual_seed(SEED)
    joint=variant=='joint'
    cfg=model_cfg(variant)
    model=init_segmentor(cfg,INIT)
    # Fail if any shared parameter from the pretrained backbone or decoder was missed.
    old=torch.load(INIT,map_location='cpu')['state_dict']
    weights=model.state_dict()
    common={k for k in weights if 'contrast_adapters' not in k and 'detail_fusion' not in k and 'refine.' not in k}
    assert common<=old.keys(),sorted(common-old.keys())[:10]
    assert all(torch.equal(weights[k].cpu(),old[k]) for k in common), 'shared initialization mismatch'
    del old
    groups=[[],[],[]]
    for n,p in model.named_parameters():
        fresh='contrast_adapters' in n or 'detail_fusion' in n or 'refine.' in n
        groups[2 if fresh else int(not n.startswith('backbone.'))].append(p)
    lrs=[8e-6,3e-5,1.5e-4]
    opt=torch.optim.AdamW([dict(params=g,lr=lr) for g,lr in zip(groups,lrs)],weight_decay=.01)
    ds=MaritimeScenes(args.steps*args.batch)
    selection=calibration_sample()
    resume=out/'latest_20261124.pth'
    best=out/'best_20261124.pth'
    start=0;best_q=-1.
    if resume.exists():
        ck=torch.load(resume,map_location='cpu')
        assert ck['args']==vars(args)
        model.load_state_dict(ck['state_dict'])
        opt.load_state_dict(ck['optimizer'])
        start=ck['step'];best_q=ck['best_q']
        torch.set_rng_state(ck['cpu_rng']);torch.cuda.set_rng_state(ck['gpu_rng']);del ck
    print(variant,'start',datetime.now(), 'steps',args.steps,'batch',args.batch,'trainable groups',
          [sum(p.numel() for p in g) for g in groups],flush=True)
    loader=DataLoader(Subset(ds,range(start*args.batch,len(ds))),batch_size=args.batch,
                      num_workers=4,pin_memory=True,generator=torch.Generator().manual_seed(SEED))
    tic=time.monotonic()
    model.train()
    for step,(images,targets) in enumerate(loader,start+1):
        factor=min(1.,step/250)*(.05+.95*(1+math.cos(math.pi*step/args.steps))/2)
        for group,lr in zip(opt.param_groups,lrs):group['lr']=lr*factor
        opt.zero_grad(set_to_none=True)
        loss=compute_loss(model,images.cuda(non_blocking=True),targets.cuda(non_blocking=True),joint)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
        if step==start+1:
            for key,mod in [('stem',model.backbone.patch_embed),('last_stage',model.backbone.layers[-2]),
                            ('decoder',model.decode_head.conv_seg)]:
                grad=sum(p.grad.abs().sum().item() for p in mod.parameters() if p.grad is not None)
                assert grad>0,(key,grad)
                print('gradient',key,grad,flush=True)
        opt.step()
        if step in (1,10) or step%100==0:
            secs=(time.monotonic()-tic)/(step-start)
            print(datetime.now().isoformat(timespec='seconds'),variant,step,'loss',round(loss.item(),4),
                  'grad norm',round(norm.item(),3),'sec/step',round(secs,3),
                  'ETA train',datetime.now()+timedelta(seconds=secs*(args.steps-step)),flush=True)
        if step%4000==0 or step==args.steps:
            metrics=assess(model,ROOT/'train',selection)
            print('selection',variant,step,metrics,flush=True)
            with (out/'selection_20261124.jsonl').open('a') as f:
                f.write(json.dumps(dict(step=step,**metrics))+'\n')
            if metrics['Q']>best_q:
                best_q=metrics['Q']
                save_atomic(dict(state_dict=model.state_dict(),meta=dict(CLASSES=model.CLASSES,PALETTE=model.PALETTE)),best)
            model.train()
        if step%500==0 or step==args.steps:
            save_atomic(dict(state_dict=model.state_dict(),optimizer=opt.state_dict(),args=vars(args),
                             cpu_rng=torch.get_rng_state(),gpu_rng=torch.cuda.get_rng_state(),
                             step=step,best_q=best_q),resume)
    model.load_state_dict(torch.load(best,map_location='cpu')['state_dict'])
    model.eval()
    val=ROOT/'val'
    pred_dir=out/'predictions'
    pred_dir.mkdir(exist_ok=True)
    for n in (val/'image_list.txt').read_text().splitlines():
        result=inference_segmentor(model,str(val/'images'/(n+'.jpg')))[0].astype('uint8')
        Image.fromarray(result).save(pred_dir/(n+'.png'))
    for part in ['all','fog']:
        e=evaluator(val)
        if part=='fog':e.image_list=[n for n in e.image_list if n in fog_names(val)]
        e.evaluate(str(pred_dir),str(out/'scores'/part),variant+' '+part)
    done.write_text(json.dumps(dict(time=datetime.now().isoformat(),step=args.steps,best_Q_calibration=best_q)))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--steps',type=int,default=12000)
    parser.add_argument('--batch',type=int,default=2)
    args=parser.parse_args()
    cv2.setNumThreads(1)
    for variant in ('joint','control'):
        train(variant,args)
        torch.cuda.empty_cache()
