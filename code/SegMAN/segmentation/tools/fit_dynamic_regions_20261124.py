"""Fit and calibrate a proposal verifier entirely on LaRS training annotations."""
from collections import defaultdict
from datetime import datetime,timedelta
import json
from pathlib import Path
import time

import cv2
from mmcv.parallel import collate,scatter
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from mmseg.apis import inference_segmentor
from mmseg.apis.inference import LoadImage
from mmseg.datasets.pipelines import Compose
from train_dynamic_detail_20261124 import OUT, ROOT, SEED, load_model, save_atomic
from eval_dynamic_detail_20261124 import evaluator, fog_names,score_val,calibration_sample


def main():
    cv2.setNumThreads(1)
    torch.manual_seed(SEED)
    rng=np.random.default_rng(SEED)
    root=ROOT/'train'
    model=load_model(OUT/'trained_20261124.pth')
    pipe=Compose([LoadImage()]+model.cfg.data.test.pipeline[1:])
    ann=evaluator(root).annotations
    fog=fog_names(root)
    split=json.loads((OUT/'split_20261124.json').read_text())
    groups=defaultdict(list)
    for n in split['fit']:
        dyn=any(s['category_id']>=11 and not s.get('iscrowd') for s in ann[n]['segments_info'])
        groups[(n in fog,dyn)].append(n)
    fit=sorted(n for g in groups.values() for n in rng.choice(g,min(48,len(g)),replace=False).tolist())
    cal=calibration_sample()
    assert not set(fit)&set(cal)
    print('proposal gate fit/calibration frames',len(fit),len(cal),flush=True)
    def extract(n):
        sample=pipe(dict(img=str(root/'images'/(n+'.jpg'))))
        bat=scatter(collate([sample],samples_per_gpu=1),[torch.device('cuda:0')])[0]
        with torch.no_grad():return model.proposals(bat['img'],bat['img_metas'])
    def truth(n):
        return (np.array(Image.open(root/'semantic_masks'/(n+'.png'))),
                np.array(Image.open(root/'panoptic_masks'/(n+'.png')).convert('RGB')))
    features=[];labels=[]
    start=time.monotonic()
    for i,n in enumerate(fit,1):
        base,ids,keep,f=extract(n)
        if len(keep):
            sem,pan=truth(n)
            a=pan.astype(np.int32)
            seg=a[:,:,0]+256*a[:,:,1]+65536*a[:,:,2]
            things=[s['id'] for s in ann[n]['segments_info'] if s['category_id']>=11 and not s.get('iscrowd')]
            area=np.bincount(ids.ravel()).clip(1)
            pos=np.bincount(ids[np.isin(seg,things)],minlength=len(area))[keep]/area[keep]
            water=np.bincount(ids[sem==1],minlength=len(area))[keep]/area[keep]
            valid=(pos>=.15)|(water>=.95)
            features.extend(f[valid]);labels.extend((pos[valid]>=.15).tolist())
        if i==5 or i%40==0:
            speed=(time.monotonic()-start)/i
            eta=datetime.now()+timedelta(seconds=speed*(len(fit)-i))
            print('extraction',i,len(fit),'sec/frame',round(speed,2),'ETA(fit data)',eta,flush=True)
    x=torch.from_numpy(np.stack(features))
    y=torch.tensor(labels,dtype=torch.float32)
    assert min(y.sum(),len(y)-y.sum())>=10
    mean=x.mean(0);std=x.std(0).clamp_min(.02)
    x=((x-mean)/std).clamp(-8,8)
    w=torch.zeros(x.shape[1],requires_grad=True);b=torch.zeros((),requires_grad=True)
    opt=torch.optim.Adam([w,b],lr=.025)
    pos_weight=((len(y)-y.sum())/y.sum()).sqrt().clamp(1,8)
    for _ in range(300):
        opt.zero_grad()
        loss=F.binary_cross_entropy_with_logits(x@w+b,y,pos_weight=pos_weight)+.002*w.square().mean()
        loss.backward();opt.step()
    with torch.no_grad():
        model.gate_mean.copy_(mean);model.gate_std.copy_(std)
        model.gate_weight.copy_(w);model.gate_bias.copy_(b)
        model.use_region_gate.fill_(True)
    print('gate fitted',datetime.now(),'positive/total',int(y.sum()),len(y),flush=True)
    thresholds=[.25,.45,.65,.80,.92,1.01]
    engines={k:evaluator(root) for k in thresholds}
    for i,n in enumerate(cal,1):
        sem,pan=truth(n)
        base,ids,keep,f=extract(n)
        prob=model.proposal_scores(f)
        for c,e in engines.items():
            pred=model.merge_regions(base,ids,keep,prob,c)
            e.evaluate_image(pred,sem,pan,ann[n],n)
        if i%20==0:print('gate calibration',i,len(cal),flush=True)
    scores={k:e.maritime_metrics.summary() for k,e in engines.items()}
    best=max(thresholds,key=lambda k:(scores[k]['F1'],k))
    model.gate_cutoff.fill_(best)
    (OUT/'region_calibration_20261124.json').write_text(json.dumps(dict(
        fit=fit,calibration=cal,positive=int(y.sum()),total=len(y),scores=scores,threshold=best),indent=2))
    dest=OUT/'SegMAN_B_dynamic_regions_20261124.pth'
    save_atomic(dict(state_dict=model.state_dict(),meta=dict(CLASSES=model.CLASSES,PALETTE=model.PALETTE)),dest)
    print('gate weight saved',datetime.now(),best,{k:round(s['F1'],2) for k,s in scores.items()},flush=True)
    del model
    model=load_model(dest)
    val=ROOT/'val'
    directory=OUT/'predictions'/'dynamic_regions'
    directory.mkdir(parents=True,exist_ok=True)
    for n in (val/'image_list.txt').read_text().splitlines():
        mask=inference_segmentor(model,str(val/'images'/(n+'.jpg')))[0]
        p=directory/(n+'.png')
        tmp=p.with_suffix('.partial')
        Image.fromarray(mask.astype('uint8')).save(tmp,format='PNG')
        tmp.replace(p)
    score_val('dynamic_regions')
    print('finished',datetime.now(),flush=True)


if __name__=='__main__':
    main()
