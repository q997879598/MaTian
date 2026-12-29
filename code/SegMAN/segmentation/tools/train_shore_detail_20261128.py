"""Train a waterline and small-obstacle refiner, checkpoint and validate before a published shutdown time."""
import copy
import csv
import fcntl
import json
import math
import os
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import cv2
import mmcv
import numpy as np
import torch
from mmcv.utils import import_modules_from_strings
from mmseg.apis import inference_segmentor,init_segmentor
from torch.nn import functional as F
from torch.utils.data import DataLoader,Subset
from eval_dynamic_detail_20261124 import evaluator,fog_names
from shore_crops_20261128 import ShoreCrops,ROOT,SEED
from train_scale_refine_20261127 import annotations,summary

OUT=Path('outputs/segman_b_shore_detail_20261128')
CFG='local_configs/segman/base/segman_b_shore_detail_20261128.py'
PARENT_CFG='local_configs/segman/base/segman_b_pixel_maritime_20261128.py'
PARENT=Path('outputs/segman_b_pixel_maritime_20261128/best_pixel_maritime_20261128.pth')
BEST=OUT/'best_shore_detail_20261128.pth'
LATEST=OUT/'latest_shore_detail_20261128.pth'
PLAN=OUT/'shutdown_plan_20261128.json'
BASE=OUT/'reference_calibration_20261128.json'
STEPS=8000
BATCH=2
INTERVAL=2000
TZ=ZoneInfo('Asia/Shanghai')


def stamp(t=None):
    return datetime.fromtimestamp(time.time() if t is None else t,TZ).isoformat(timespec='seconds')


def write(path,data,weights=False):
    tmp=path.with_name(path.stem+'_partial_20261128'+path.suffix)
    if weights:torch.save(data,tmp)
    else:tmp.write_text(json.dumps(data,indent=2,allow_nan=False))
    os.replace(tmp,path)


def load(cfg,weights):
    cfg=mmcv.Config.fromfile(cfg)
    import_modules_from_strings(**cfg.custom_imports)
    return init_segmentor(cfg,str(weights)).eval()


def make_selection(ds):
    rng=np.random.default_rng(SEED)
    bins=defaultdict(list)
    for n in ds.cal:
        tiny=any(s['category_id'] in ds.things and not s.get('iscrowd') and
                 np.hypot(*s['bbox'][2:])<=32 for s in ds.records[n])
        bins[n in ds.is_fog,tiny,n.startswith('mastr_')].append(n)
    # Equal caps avoid letting the largest source dominate checkpoint selection.
    names=sorted(n for group in bins.values() for n in rng.choice(sorted(group),min(12,len(group)),replace=False).tolist())
    assert not set(names)&set(ds.fit)
    assert not {s.rsplit('_',1)[0] for s in names}&{s.rsplit('_',1)[0] for s in ds.fit}
    return names


@torch.inference_mode()
def assess(model,root,names,save_details=False):
    model.eval()
    e=evaluator(root); ef=evaluator(root); fog=fog_names(root)
    frames=[]; elapsed=[]; tic=time.monotonic()
    for i,n in enumerate(names):
        torch.cuda.synchronize(); t=time.monotonic()
        mask=inference_segmentor(model,str(root/'images'/(n+'.jpg')))[0]
        torch.cuda.synchronize()
        if i>=5:elapsed.append(time.monotonic()-t)
        sem,pan=annotations(root,n)
        row,_=e.evaluate_image(mask,sem,pan,e.annotations[n],n)
        if n in fog:ef.evaluate_image(mask,sem,pan,ef.annotations[n],n)
        frames.append(dict(image=n,fog=n in fog,**row))
    metrics=dict(all=summary(e),fog=summary(ef),frames=len(names),fog_frames=sum(n in fog for n in names),
                 measured_seconds=time.monotonic()-tic,fps=len(elapsed)/sum(elapsed))
    if save_details:
        with (OUT/'frames_20261128.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=frames[0]);w.writeheader();w.writerows(frames)
        write(OUT/'segments_20261128.json',e.maritime_metrics._frame_data)
    return metrics


def weighted(loss,weight):
    return (loss*weight).sum()/weight.sum().clamp_min(1)


def gate_loss(logit,target,valid):
    gt=target.float()
    bce=F.binary_cross_entropy_with_logits(logit,gt,reduction='none')
    prob=logit.sigmoid()
    pos=((1-prob).square()*bce)
    neg=(prob.square()*bce)
    return .5*weighted(pos,gt*valid)+.5*weighted(neg,(1-gt)*valid)


def train_loss(model,teacher,img,gt):
    sem=gt[:,0].long();dy=gt[:,1];edge=gt[:,2].bool(); tiny=gt[:,3].bool()
    valid=(sem<3);dynamic=(dy==1)
    with torch.no_grad():
        levels=model.extract_feat(img)
        teacher_four=teacher.four_logits(levels)
        teacher_logits=F.interpolate(teacher.merge(teacher_four),sem.shape[-2:],mode='bilinear',align_corners=False)
        teacher_prob=teacher_logits.softmax(1)
    raw,aux=model.native_logits(img,levels)
    logits=raw[:,:3];prob=logits.softmax(1)
    weight=valid.float()*(1+2*edge.float()+2*dynamic.float()+4*tiny.float())
    ce=F.cross_entropy(logits,sem,ignore_index=255,reduction='none')
    seg=weighted(ce,weight)
    # Hard water negatives penalize the most obstacle-like labelled water pixels.
    water=(sem==1)
    hard_values=ce.masked_fill(~water,0).flatten(1).topk(k=1536,dim=1).values
    hard=hard_values.mean()
    sub=F.binary_cross_entropy_with_logits(raw[:,3],dynamic.float(),reduction='none')
    subtype=weighted(sub,((sem==0)&(dy!=255)).float()*(1+3*dynamic.float()))
    # Coverage hinge is averaged per crop so tiny waterborne objects carry real weight.
    count=tiny.sum((1,2));coverage=(prob[:,0]*tiny).sum((1,2))/count.clamp_min(1)
    cover=weighted((.8-coverage).clamp_min(0),count>0)
    eg=gate_loss(aux[:,2],edge,valid)
    dg=gate_loss(aux[:,3],dynamic,valid&(dy!=255))
    confidence,label=teacher_prob.max(1)
    anchor=valid&(label==sem)&(confidence>.88)&~edge&~dynamic
    kl=F.kl_div(logits.log_softmax(1),teacher_prob,reduction='none').sum(1)
    total=seg+.14*hard+.22*subtype+.18*cover+.12*eg+.10*dg+.25*weighted(kl,anchor)
    return total


def selection_score(m):
    return .70*m['all']['Q']+.15*m['fog']['F1']+.15*m['all']['WE_acc']


def rank(m,ref):
    within=m['all']['mIoU']>=ref['all']['mIoU']-.25 and m['all']['Pr']>=ref['all']['Pr']-1.0
    return (int(within),selection_score(m))


def plan(step,seconds_per_step,ref):
    now=time.time()
    eval_per=ref['measured_seconds']/ref['frames']
    future_cal=math.ceil((STEPS-step)/INTERVAL)
    before_last=(STEPS-step)*seconds_per_step+max(0,future_cal-1)*ref['measured_seconds']
    finish=now+before_last+ref['measured_seconds']+198*eval_per+40
    # Keep an explicit evaluation reserve if the machine subsequently slows down.
    reserve=max(720,math.ceil((ref['frames']+198)*max(1.1,eval_per)*1.8+120))
    recommended=math.ceil((finish+max(900,.30*(finish-now))+reserve/2)/300)*300
    return dict(timezone='Asia/Shanghai',measured_at=stamp(now),warmup_step=step,
                seconds_per_train_step=seconds_per_step,seconds_per_calibration_frame=eval_per,
                estimated_last_update=stamp(now+before_last),estimated_validation_complete=stamp(finish),
                recommended_shutdown=stamp(recommended),shutdown_epoch=recommended,
                training_cutoff_epoch=recommended-reserve,training_cutoff=stamp(recommended-reserve),
                reserve_seconds=reserve,target_steps=STEPS,estimated_final_epoch=finish)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    lock=(OUT/'training_20261128.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (OUT/'complete_20261128.json').exists():return
    torch.manual_seed(SEED);torch.set_num_threads(2);cv2.setNumThreads(1)
    ds=ShoreCrops(STEPS*BATCH); names=make_selection(ds)
    write(OUT/'split_20261128.json',dict(fit=ds.fit,calibration=names,real_fog_tiny_frames=len(ds.fog_tiny)))
    model=load(CFG,PARENT)
    parent_state=torch.load(PARENT,map_location='cpu')['state_dict']
    assert all(torch.equal(model.state_dict()[k].cpu(),v) for k,v in parent_state.items())
    del parent_state
    teacher=copy.deepcopy(model.decode_head).eval().requires_grad_(False)
    model.requires_grad_(False)
    old_modules=[model.decode_head.detail_fusion,model.decode_head.refine]
    new_modules=[model.rgb_detail,model.level_detail,model.shore_detail]
    def trainable(modules):
        for mod in modules:mod.requires_grad_(True)
        return [p for mod in modules for p in mod.parameters()]
    oldp,newp=trainable(old_modules),trainable(new_modules)
    opt=torch.optim.AdamW([dict(params=oldp,lr=1.2e-5),dict(params=newp,lr=2e-4)],weight_decay=.01)
    if not BASE.exists():
        parent=load(PARENT_CFG,PARENT)
        n=names[0];path=str(ROOT/'train/images'/(n+'.jpg'))
        with torch.inference_mode():
            old=inference_segmentor(parent,path)[0];new=inference_segmentor(model,path)[0]
        diff=float(np.mean(old!=new))
        assert diff<.0003,f'Zero-init equivalence failed: {diff}'
        ref=assess(parent,ROOT/'train',names)
        ref['zero_init_different_fraction']=diff
        write(BASE,ref)
        print('reference',len(names),'frames',round(ref['measured_seconds'],1),'seconds','Q',ref['all']['Q'],flush=True)
        del parent;torch.cuda.empty_cache()
    ref=json.loads(BASE.read_text())
    start=0;best_rank=(-1,-1.);best_step=0
    if LATEST.exists():
        ck=torch.load(LATEST,map_location='cpu')
        model.load_state_dict(ck['state_dict']);opt.load_state_dict(ck['optimizer'])
        start=ck['step'];best_rank=tuple(ck['best_rank']);best_step=ck['best_step']
        torch.set_rng_state(ck['cpu_rng']);torch.cuda.set_rng_state(ck['gpu_rng']);del ck
    def checkpoint(step):
        write(LATEST,dict(state_dict=model.state_dict(),optimizer=opt.state_dict(),step=step,best_rank=best_rank,
                          best_step=best_step,cpu_rng=torch.get_rng_state(),gpu_rng=torch.cuda.get_rng_state()),True)
    def select(step):
        nonlocal best_rank,best_step
        m=assess(model,ROOT/'train',names);score=rank(m,ref)
        write(OUT/f'calibration_step{step}_20261128.json',m)
        if score>best_rank:
            best_rank=score;best_step=step
            write(BEST,dict(state_dict=model.state_dict(),meta=dict(CLASSES=model.CLASSES,PALETTE=model.PALETTE,
                        step=step,source=str(PARENT))),True)
        print('selection',step,m['all']['Q'],m['all']['WE_acc'],'best',best_step,flush=True)
    loader=DataLoader(Subset(ds,range(start*BATCH,len(ds))),batch_size=BATCH,num_workers=4,pin_memory=True,
                      generator=torch.Generator().manual_seed(SEED),persistent_workers=True)
    print('TRAIN START',stamp(),'start',start,'target',STEPS,'calibration',len(names),'fit pool',len(ds.fit),
          'updated params',[sum(p.numel() for p in g) for g in [oldp,newp]],flush=True)
    deadline=json.loads(PLAN.read_text()) if PLAN.exists() else None
    if deadline and deadline['shutdown_epoch']<time.time():
        deadline=None  # A fresh resumed session gets a fresh timing estimate.
    step=start;tic=time.monotonic();warm=tic
    for step,(image,gt) in enumerate(loader,start+1):
        model.eval()  # Keep pretrained running statistics fixed during decoder fine tuning.
        t=(step-1)/STEPS
        rate=min(1.,step/150)*(.12+.88*(1+math.cos(math.pi*t))/2)
        for g,lr in zip(opt.param_groups,[1.2e-5,2e-4]):g['lr']=lr*rate
        loss=train_loss(model,teacher,image.cuda(non_blocking=True),gt.cuda(non_blocking=True))
        opt.zero_grad(set_to_none=True);loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(oldp+newp,3.,error_if_nonfinite=True)
        if step==start+1:
            assert any(p.grad is not None and p.grad.abs().sum()>0 for p in oldp)
            assert any(p.grad is not None and p.grad.abs().sum()>0 for p in newp)
        opt.step()
        if step==start+20:
            torch.cuda.synchronize();warm=time.monotonic()
        if step in (start+1,start+20) or step%100==0:
            torch.cuda.synchronize()
            print('update',step,'loss',round(loss.item(),4),'gradient norm',round(norm.item(),3),'at',stamp(),flush=True)
        if step==start+5:checkpoint(step)
        if step==start+100 and not deadline:
            ts=(time.monotonic()-warm)/80
            deadline=plan(step,ts,ref);write(PLAN,deadline)
            print('SHUTDOWN PLAN',json.dumps(deadline),flush=True)
        stop_early=bool(deadline and time.time()>=deadline['training_cutoff_epoch'])
        if step%INTERVAL==0 or step==STEPS or stop_early:select(step)
        if step%250==0 or step==STEPS or stop_early:checkpoint(step)
        if stop_early:break
    if not BEST.exists():select(step);checkpoint(step)
    del teacher,loader
    model.load_state_dict(torch.load(BEST,map_location='cpu')['state_dict'],strict=True)
    val=ROOT/'val';files=(val/'image_list.txt').read_text().splitlines()
    assert len(files)==198
    metrics=assess(model,val,files,save_details=True)
    metrics['best_training_calibration_step']=best_step;metrics['training_steps']=step
    prior=json.loads((PARENT.parent/'validation_20261128.json').read_text())
    metrics['delta_vs_pixel']={s:{k:metrics[s][k]-prior[s][k] for k in ('Q','F1','mIoU','Pr','Re','WE_acc','FP','FN')} for s in ('all','fog')}
    write(OUT/'validation_20261128.json',metrics)
    write(OUT/'complete_20261128.json',dict(finished=stamp(),step=step,best_step=best_step,
        best_checkpoint=str(BEST),metrics=metrics,calibration_preferred_to_parent=best_rank>rank(ref,ref)))
    print('COMPLETE',stamp(),'Q',metrics['all']['Q'],'fog Q',metrics['fog']['Q'],flush=True)


if __name__=='__main__':main()
