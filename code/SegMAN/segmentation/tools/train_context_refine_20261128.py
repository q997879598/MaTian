"""Fit native-pixel RGB/evidence correction on 794 train frames; select on 225 other train frames."""
import csv
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import mmcv
import numpy as np
import torch
from mmcv.utils import import_modules_from_strings
from mmseg.apis import inference_segmentor, init_segmentor
from torch.nn import functional as F

from cache_evidence_20261127 import ROOT, RUN, PARENT
from train_scale_refine_20261127 import annotations, atomic_json, evaluator, fog_metrics, fog_names, load_cached, summary
from mmseg.models.segmentors.context_refine_20261128 import LocalContext, corrected, pack_evidence, parent_prob
from train_dynamic_detail_20261124 import save_atomic

SEED = 20261128
OUT = Path('outputs/segman_b_context_refine_20261128')
BEST = OUT/'best_context_refine_20261128.pth'
LOCAL = OUT/'context_head_20261128.pth'
CFG = 'local_configs/segman/base/segman_b_context_refine_20261128.py'
CACHE = RUN/'cache_20261127'
SIDE = 96
OPTIONS = dict(raw=(0.,0.),mild=(.5,0.),standard=(1.,0.),cautious=(1.,-.55),
               precision=(.8,-1.),recall=(.85,.4))


def load(checkpoint):
    cfg=mmcv.Config.fromfile(CFG)
    import_modules_from_strings(**cfg.custom_imports)
    return init_segmentor(cfg,str(checkpoint)).eval()


def frame_samples(pair):
    i,n=pair
    rng=np.random.default_rng(SEED+i)
    root=ROOT/'train'
    image=cv2.imread(str(root/'images'/(n+'.jpg')))
    q=load_cached(CACHE,n)[:3]
    packed=pack_evidence(image,q)
    sem,pan=annotations(root,n)
    h,w=sem.shape
    if min(h,w)<SIDE:
        raise ValueError(f'Patch larger than image {n}')
    dynamic=(pan[:,:,0]>=11)&(sem==0)
    hard_water=(sem==1)&(q[:,0].max(0)>65)
    false_neg=(sem==0)&(q[:,0].mean(0)<128)
    water=(sem==1).astype(np.uint8)
    edge=cv2.morphologyEx(water,cv2.MORPH_GRADIENT,np.ones((7,7),np.uint8)).astype(bool)
    def centers(mask,count):
        nlabels,_,stats,centroids=cv2.connectedComponentsWithStats(mask.astype(np.uint8))
        comps=np.arange(1,nlabels)
        if len(comps):
            area=stats[1:,cv2.CC_STAT_AREA]
            weight=1/np.maximum(area,9)**.28
            choices=rng.choice(comps,count,replace=True,p=weight/weight.sum())
            return [(int(centroids[k][1]),int(centroids[k][0])) for k in choices]
        return [(int(rng.integers(h)),int(rng.integers(w))) for _ in range(count)]
    coords=centers(dynamic,2)+centers(hard_water,3)+centers(false_neg,1)
    ys,xs=np.nonzero(edge)
    if len(ys):
        j=int(rng.integers(len(ys)))
        coords.append((int(ys[j]),int(xs[j])))
    else:
        coords.append((h//2,w//2))
    coords.append((int(rng.integers(h)),int(rng.integers(w))))
    patches=[]
    labels=np.stack([sem,dynamic.astype(np.uint8)])
    for cy,cx in coords:
        y=int(np.clip(cy-SIDE//2+rng.integers(-12,13),0,h-SIDE))
        x=int(np.clip(cx-SIDE//2+rng.integers(-12,13),0,w-SIDE))
        window=np.s_[:,y:y+SIDE,x:x+SIDE]
        patches.append(np.concatenate([packed[window],labels[window]]))
    return np.stack(patches)


def fit(names):
    model=LocalContext().cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.0014,weight_decay=.01)
    rows=np.empty((len(names),8,17,SIDE,SIDE),np.uint8)
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i,data in enumerate(pool.map(frame_samples,enumerate(names))):
            rows[i]=data
            if (i+1)%150==0: print('context training frames',i+1,len(names),flush=True)
    rows=torch.from_numpy(rows.reshape(-1,17,SIDE,SIDE))
    if os.environ.get('WAIT_PREVIOUS_EXPORT','0')=='1':
        previous=Path('outputs/segman_b_appearance_refine_20261127/validation_20261127.json')
        print('training patches ready; waiting for appearance validation before GPU optimization',flush=True)
        while not previous.exists():time.sleep(8)
    restart=OUT/'resume_context_20261128.pth'
    start=0
    if restart.exists():
        state=torch.load(restart,map_location='cpu')
        model.load_state_dict(state['model']);opt.load_state_dict(state['opt'])
        torch.set_rng_state(state['cpu']);torch.cuda.set_rng_state(state['gpu'])
        start=state['step']
    for i in range(start,1400):
        if i==950:
            for group in opt.param_groups:group['lr']=.00045
        batch=rows[torch.randint(len(rows),(16,))].cuda()
        if i%2:batch=batch.flip([-1])
        x=batch[:,:15].float()/255.
        sem=batch[:,15].long()
        dynamic=batch[:,16].float()
        raw=parent_prob(x)
        delta=model(x)
        logits=corrected(raw,delta,1.,0.)
        px=F.cross_entropy(logits,sem,ignore_index=255,reduction='none')
        hard_water=(sem==1)&(x[:,[3,7,11]].amax(1)>.27)
        weight=(1+2.*dynamic+2.*hard_water.float())*(sem<3)
        # Keep crops' artificial borders out of the pixel objective.
        inner=(slice(None),slice(12,-12),slice(12,-12))
        loss=(px[inner]*weight[inner]).sum()/weight[inner].sum().clamp_min(1)
        loss=loss+.001*delta.square().mean()
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),3.,error_if_nonfinite=True)
        opt.step()
        if i in (0,349,699,1049,1399):
            print('context step',i+1,'loss',round(float(loss),5),flush=True)
        if (i+1)%350==0:
            save_atomic(dict(model=model.state_dict(),opt=opt.state_dict(),cpu=torch.get_rng_state(),
                             gpu=torch.cuda.get_rng_state(),step=i+1),restart)
    save_atomic(model.state_dict(),LOCAL)
    atomic_json(OUT/'training_20261128.json',dict(frames=len(names),patches=len(rows),steps=1400,
                trainable_params=sum(p.numel() for p in model.parameters()),patch_side=SIDE))


@torch.inference_mode()
def calibrate(model,names):
    root=ROOT/'train';fog=fog_names(root)
    engines={k:evaluator(root) for k in OPTIONS};fog_rows={k:[] for k in OPTIONS}
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i,n in enumerate(names,1):
            im=cv2.imread(str(root/'images'/(n+'.jpg')))
            q=load_cached(CACHE,n)[:3]
            masks=model.masks(pack_evidence(im,q),OPTIONS)
            sem,pan=annotations(root,n)
            def score(k):
                engine=engines[k]
                row,_=engine.evaluate_image(masks[k],sem,pan,engine.annotations[n],n)
                if n in fog:fog_rows[k].append(row)
            list(pool.map(score,OPTIONS))
            if i%50==0:print('context calibration',i,len(names),flush=True)
    results={k:summary(e) for k,e in engines.items()}
    for k,r in results.items():
        r['fog_F1']=fog_metrics(fog_rows[k])
        r['selection_score']=.75*r['Q']+.15*r['fog_F1']+.10*r['WE_acc']
    eligible=[k for k,r in results.items() if r['mIoU']>=results['raw']['mIoU']-.35]
    choice=max(eligible,key=lambda k:results[k]['selection_score'])
    model.context_setting.copy_(model.context_setting.new_tensor(OPTIONS[choice]))
    atomic_json(OUT/'calibration_20261128.json',dict(results=results,choice=choice,n=len(names),
                fog=sum(n in fog for n in names),settings=OPTIONS[choice]))
    print('context choice',choice,[(k,round(v['Q'],3)) for k,v in results.items()],flush=True)
    save_atomic(dict(state_dict=model.state_dict(),meta=dict(CLASSES=model.CLASSES,PALETTE=model.PALETTE)),BEST)


@torch.inference_mode()
def validate(model):
    root=ROOT/'val';fog=fog_names(root)
    names=(root/'image_list.txt').read_text().splitlines()
    assert len(names)==198
    all_engine=evaluator(root);fog_engine=evaluator(root);rows=[];elapsed=[]
    for i,n in enumerate(names):
        path=str(root/'images'/(n+'.jpg'))
        torch.cuda.synchronize();tick=time.monotonic()
        mask=inference_segmentor(model,path)[0]
        torch.cuda.synchronize()
        if i>=5:elapsed.append(time.monotonic()-tick)
        if i==0:
            same=inference_segmentor(model,cv2.imread(path))[0]
            assert np.array_equal(same,mask),'Array and filename model entries differ'
        sem,pan=annotations(root,n)
        row,_=all_engine.evaluate_image(mask,sem,pan,all_engine.annotations[n],n)
        rows.append(dict(image=n,fog=n in fog,**row))
        if n in fog:fog_engine.evaluate_image(mask,sem,pan,fog_engine.annotations[n],n)
        if (i+1)%50==0:print('context validation',i+1,len(names),flush=True)
    with (OUT/'frames_20261128.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    atomic_json(OUT/'segments_20261128.json',all_engine.maritime_metrics._frame_data)
    result=dict(all=summary(all_engine),fog=summary(fog_engine),fps=len(elapsed)/sum(elapsed),
                params=sum(p.numel() for p in model.parameters()),frames=len(names),fog_frames=sum(n in fog for n in names))
    atomic_json(OUT/'validation_20261128.json',result)
    print('context complete',json.dumps(result),flush=True)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(SEED);torch.set_num_threads(2);cv2.setNumThreads(1)
    split=json.loads((RUN/'split_20261127.json').read_text())
    if not BEST.exists():
        if not LOCAL.exists():fit(split['fit'])
        model=load(PARENT)
        model.context_refiner.load_state_dict(torch.load(LOCAL,map_location='cpu'))
        calibrate(model,split['calibration'])
        del model;torch.cuda.empty_cache()
    # Time this model with exclusive GPU access once the earlier run is complete.
    if os.environ.get('WAIT_PREVIOUS_EXPORT','0')=='1':
        prev=Path('outputs/segman_b_resume_20261128/run_summary_20261128.json')
        while not prev.exists():time.sleep(8)
    validate(load(BEST))


if __name__=='__main__':
    main()
