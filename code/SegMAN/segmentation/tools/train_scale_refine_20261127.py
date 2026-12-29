"""Fit pixel/region refinement on training frames and choose operating point on held-out training sequences."""
import argparse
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
from PIL import Image
from torch.nn import functional as F

from cache_evidence_20261127 import PARENT, ROOT, RUN, SEED
from eval_dynamic_detail_20261124 import evaluator, fog_names
from mmseg.models.segmentors.scale_refine_20261127 import candidates
from train_dynamic_detail_20261124 import save_atomic

CFG='local_configs/segman/base/segman_b_scale_refine_20261127.py'
BEST=RUN/'best_scale_refine_20261127.pth'
# Blend of learned pixels with the original scale mean; component rejection,
# acceptance and minimum high-resolution support. Fixed before scoring validation.
SETTINGS = {
    'pixel': (1.,-1.,2.,.52),
    'mild': (.5,.20,.70,.60),
    'balanced': (1.,.40,.65,.50),
    'precision': (1.,.60,.80,.58),
    'recall': (.7,.25,.50,.44),
    'region': (0.,.40,.75,.55),
    'strict': (.6,.72,.85,.62),
}


def atomic_json(path, obj):
    tmp=path.with_suffix('.partial_20261127')
    tmp.write_text(json.dumps(obj,indent=2))
    os.replace(tmp,path)


def load_model(checkpoint):
    cfg=mmcv.Config.fromfile(CFG)
    import_modules_from_strings(**cfg.custom_imports)
    return init_segmentor(cfg,str(checkpoint)).eval()


def annotations(root,n):
    sem=np.array(Image.open(root/'semantic_masks'/(n+'.png')))
    pan=np.array(Image.open(root/'panoptic_masks'/(n+'.png')).convert('RGB'))
    return sem,pan


def load_cached(directory, n):
    p=directory/(n+'_20261127.npz')
    start=time.monotonic()
    while not p.exists():
        if time.monotonic()-start>900:
            raise RuntimeError(f'Evidence cache unavailable for {n}. Check cache_20261127.log')
        time.sleep(2)
    with np.load(p) as cache:
        return cache['q']


def draw(mask,limit,rng):
    indices=np.flatnonzero(mask)
    return rng.choice(indices,min(limit,len(indices)),replace=False)


def fit_example(directory, entry):
    i,n=entry
    rng=np.random.default_rng(SEED+i)
    q=load_cached(directory,n)
    sem,pan=annotations(ROOT/'train',n)
    valid=sem<3
    dynamic=(pan[:,:,0]>=11)&(sem==0)
    rough=(q[:,0].max(0)>=65)
    disagreement=(q[:,:3].max(1).min(0)<210)
    kernel=np.ones((9,9),np.uint8)
    water=(sem==1).astype(np.uint8)
    edge=cv2.morphologyEx(water,cv2.MORPH_GRADIENT,kernel).astype(bool)
    pools=[(valid,600),(valid&edge,500),(valid&disagreement,260),
           (dynamic,160),(valid&rough&(sem==1),220)]
    indices=np.unique(np.concatenate([draw(mask,count,rng) for mask,count in pools]))
    y,x=np.unravel_index(indices,sem.shape)
    pix=q[:,:,y,x].transpose(2,0,1)
    tar=sem[y,x]
    ids,_,features=candidates(q)
    obs=(sem==0)
    total=np.bincount(ids.ravel(),minlength=len(features)+1)[1:].clip(1)
    def fraction(mask):
        return np.bincount(ids[mask],minlength=len(features)+1)[1:]/total
    # Keep small true dynamic objects even when the loose proposal extends into water.
    pos=(fraction(obs)>=.22) | (fraction(dynamic)>=.10)
    neg=(fraction(sem==1)>=.94)&(fraction(dynamic)==0)
    good=(pos|neg)&(fraction(valid)>=.8)
    return pix,tar,features[good],pos[good]


def fit(model,names,cache):
    items=[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i,item in enumerate(pool.map(lambda entry:fit_example(cache,entry),enumerate(names)),1):
            items.append(item)
            if i%100==0:print('fit frames',i,len(names),flush=True)
    x,y,regions,positive=map(np.concatenate,zip(*items))
    x=torch.from_numpy(x).to('cuda'); y=torch.from_numpy(y).long().to('cuda')
    r=torch.from_numpy(regions).to('cuda')
    target=torch.from_numpy(positive.astype(np.float32)).to('cuda')
    if min(target.sum().item(),(1-target).sum().item())<30:
        raise ValueError('The training set has insufficient labelled proposals.')
    model.region_mean.copy_(r.mean(0));model.region_std.copy_(r.std(0).clamp_min(.04))
    params=list(model.pixel_fusion.parameters())+list(model.verifier.parameters())
    opt=torch.optim.AdamW(params,lr=.002,weight_decay=.006)
    print('pixel samples, true/total proposals',len(y),int(target.sum()),len(target),flush=True)
    for step in range(1400):
        pix_id=torch.randint(len(y),(1536,),device='cuda')
        reg_id=torch.randint(len(target),(384,),device='cuda')
        logits=model.pixel_fusion(x[pix_id].float()/255)
        pl=F.cross_entropy(logits,y[pix_id])
        region_logits=model.verifier(((r[reg_id]-model.region_mean)/model.region_std).clamp(-8,8)).flatten()
        rl=F.binary_cross_entropy_with_logits(region_logits,target[reg_id])
        loss=pl+rl
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if step==999:
            for group in opt.param_groups:group['lr']=.0006
        if step in [0,399,999,1399]:print('step',step+1,'pixel,region CE',float(pl),float(rl),flush=True)
    return {'pixel_samples':len(y),'region_samples':len(target),'positive_regions':int(target.sum()),
            'steps':1400,'trainable_params':sum(p.numel() for p in params)}


def summary(engine):
    d=engine.iou.summary();d.update(engine.maritime_metrics.summary())
    d['Q']=d['mIoU']*d['F1']/100
    return d


def fog_metrics(rows):
    tp=sum(r['TP'] for r in rows);fn=sum(r['FN'] for r in rows);fp=sum(r['FP'] for r in rows)
    return 200*tp/max(2*tp+fn+fp,1)


@torch.inference_mode()
def calibrate(model,names,cache):
    root=ROOT/'train'
    fog=fog_names(root)
    options={'parent':(0.,-1.,2.,.52),**SETTINGS}
    engines={k:evaluator(root) for k in options}
    fog_rows={k:[] for k in options}
    for i,n in enumerate(names,1):
        q=load_cached(cache,n)
        masks=model.pixel_masks(torch.from_numpy(q).cuda(),sorted({v[0] for v in options.values()}))
        ids,peak,features=candidates(q)
        prob=model.region_probability(features).cpu().numpy()
        sem,pan=annotations(root,n)
        def score(k):
            blend,reject,accept,expand=options[k]
            pred=model.verify(masks[blend],ids,peak,prob,reject,accept,expand)
            e=engines[k]
            row,_=e.evaluate_image(pred,sem,pan,e.annotations[n],n)
            if n in fog:fog_rows[k].append(row)
        with ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(score,options))
        if i%30==0:print('calibration',i,len(names),flush=True)
    result={k:summary(e) for k,e in engines.items()}
    for k,r in result.items():
        r['fog_F1']=fog_metrics(fog_rows[k])
        r['selection_score']=.75*r['Q']+.15*r['fog_F1']+.10*r['WE_acc']
    candidates_ok=[k for k,r in result.items() if r['mIoU']>=result['parent']['mIoU']-.35]
    choice=max(candidates_ok,key=lambda k:result[k]['selection_score'])
    model.settings.copy_(model.settings.new_tensor(options[choice]))
    atomic_json(RUN/'calibration_20261127.json',dict(results=result,choice=choice,settings=options[choice],
            n=len(names),fog=sum(n in fog for n in names)))
    print('selected',choice,[(k,round(v['Q'],2),round(v['fog_F1'],2)) for k,v in result.items()],flush=True)
    return choice


@torch.inference_mode()
def validate(model):
    root=ROOT/'val'
    all_e=evaluator(root);fog_e=evaluator(root);fog=fog_names(root)
    names=(root/'image_list.txt').read_text().splitlines()
    frames=[];elapsed=[]
    assert len(names)==198
    for i,n in enumerate(names):
        torch.cuda.synchronize();t=time.monotonic()
        pred=inference_segmentor(model,str(root/'images'/(n+'.jpg')))[0].astype('uint8')
        torch.cuda.synchronize()
        if i>=5:elapsed.append(time.monotonic()-t)
        sem,pan=annotations(root,n)
        row,_=all_e.evaluate_image(pred,sem,pan,all_e.annotations[n],n)
        frames.append(dict(image=n,fog=n in fog,**row))
        if n in fog:fog_e.evaluate_image(pred,sem,pan,fog_e.annotations[n],n)
        if (i+1)%50==0:print('validation',i+1,len(names),flush=True)
    with (RUN/'frames_20261127.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=frames[0].keys());writer.writeheader();writer.writerows(frames)
    atomic_json(RUN/'segments_20261127.json',all_e.maritime_metrics._frame_data)
    result=dict(all=summary(all_e),fog=summary(fog_e),fps=len(elapsed)/sum(elapsed),
                params=sum(p.numel() for p in model.parameters()),frames=len(names),fog_frames=len(fog))
    atomic_json(RUN/'validation_20261127.json',result)
    print('validation complete',json.dumps(result),flush=True)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--cache',type=Path,default=RUN/'cache_20261127')
    ap.add_argument('--validate-only',action='store_true')
    args=ap.parse_args()
    torch.manual_seed(SEED);torch.set_num_threads(2);cv2.setNumThreads(1)
    if not args.validate_only and not BEST.exists():
        split=json.loads((RUN/'split_20261127.json').read_text())
        model=load_model(PARENT)
        old=torch.load(PARENT,map_location='cpu')['state_dict']
        assert all(torch.equal(model.state_dict()[k].cpu(),v) for k,v in old.items())
        del old
        for p in model.parameters():p.requires_grad_(False)
        for module in [model.pixel_fusion,model.verifier]:module.requires_grad_(True)
        fit_path=RUN/'fitted_scale_refine_20261127.pth'
        if fit_path.exists():
            model.load_state_dict(torch.load(fit_path,map_location='cpu')['state_dict'],strict=True)
        else:
            info=fit(model,split['fit'],args.cache)
            atomic_json(RUN/'training_20261127.json',info)
            save_atomic(dict(state_dict=model.state_dict()),fit_path)
        choice=calibrate(model,split['calibration'],args.cache)
        save_atomic(dict(state_dict=model.state_dict(),meta=dict(CLASSES=model.CLASSES,PALETTE=model.PALETTE,
                     calibration_choice=choice)),BEST)
        del model;torch.cuda.empty_cache()
    validate(load_model(BEST))


if __name__=='__main__':
    main()
