"""Train an optional visual verifier; compare with the frozen parent on training sequences."""
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import mmcv
import numpy as np
import torch
from mmcv.utils import import_modules_from_strings
from mmseg.apis import init_segmentor
from torch.nn import functional as F

import train_scale_refine_20261127 as stage
from cache_evidence_20261127 import ROOT, RUN, SEED
from eval_dynamic_detail_20261124 import evaluator, fog_names
from mmseg.models.segmentors.appearance_refine_20261127 import proposal_crops
from mmseg.models.segmentors.scale_refine_20261127 import candidates
from train_dynamic_detail_20261124 import save_atomic

OUT = Path('outputs/segman_b_appearance_refine_20261127')
CFG = 'local_configs/segman/base/segman_b_appearance_refine_20261127.py'
BEST = OUT/'best_appearance_refine_20261127.pth'
CACHE = RUN/'cache_20261127'


def load(checkpoint):
    cfg = mmcv.Config.fromfile(CFG)
    import_modules_from_strings(**cfg.custom_imports)
    return init_segmentor(cfg,str(checkpoint)).eval()


def frame_crops(pair):
    i,n = pair
    rng = np.random.default_rng(SEED+i)
    q = stage.load_cached(CACHE,n)
    ids,_,features = candidates(q)
    sem,pan = stage.annotations(ROOT/'train',n)
    count = np.bincount(ids.ravel(),minlength=len(features)+1)[1:].clip(1)
    def fraction(mask):
        return np.bincount(ids[mask],minlength=len(features)+1)[1:]/count
    dyn = (pan[:,:,0]>=11)&(sem==0)
    pos = (fraction(sem==0)>=.22)|(fraction(dyn)>=.10)
    neg = (fraction(sem==1)>=.94)&(fraction(dyn)==0)
    valid = fraction(sem<3)>=.8
    keep = np.concatenate([stage.draw(mask&valid,72,rng) for mask in (pos,neg)])
    im = cv2.imread(str(ROOT/'train/images'/(n+'.jpg')))
    return proposal_crops(im,q,ids,keep),pos[keep]


def prepare(names):
    samples = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i,row in enumerate(pool.map(frame_crops,enumerate(names)),1):
            samples.append(row)
            if i%150==0:
                print('appearance training frames',i,len(names),flush=True)
    return tuple(np.concatenate(xs) for xs in zip(*samples))


def fit(model, crops, targets):
    x = torch.from_numpy(crops)
    y = torch.from_numpy(targets.astype(np.float32))
    opt = torch.optim.AdamW(model.appearance.parameters(),lr=.001,weight_decay=.02)
    model.appearance.train()
    for i in range(1000):
        ids = torch.randint(len(y),(128,))
        batch = x[ids].cuda()
        if i%2:
            batch = batch.flip([-1])
        pred = model.appearance_logits(batch)
        loss = F.binary_cross_entropy_with_logits(pred,y[ids].cuda())
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if i==699:
            for g in opt.param_groups: g['lr']=.0003
        if i in [0,499,999]:
            print('appearance step',i+1,'loss',float(loss),flush=True)
    model.eval()
    return dict(samples=len(y),positive=int(y.sum()),steps=1000,
                trainable_params=sum(p.numel() for p in model.appearance.parameters()))


@torch.inference_mode()
def calibrate(model,names):
    blend, reject, accept, expand = model.settings.tolist()
    # All presets are fixed prior to official validation; base always eligible.
    opts = {'base': (0.,reject,accept,expand), 'blend': (.45,reject,accept,expand),
            'blend_balanced':(.65,.46,.69,.53),'blend_precision':(.70,.65,.78,.58),
            'blend_recall':(.70,.30,.59,.48),'visual_precision':(1.,.65,.78,.58)}
    engines = {k:evaluator(ROOT/'train') for k in opts}
    fog = fog_names(ROOT/'train')
    fog_rows = {k:[] for k in opts}
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i,n in enumerate(names,1):
            q = stage.load_cached(CACHE,n)
            mask = model.pixel_masks(torch.from_numpy(q).cuda(),[blend])[blend]
            ids,peak,features = candidates(q)
            geom = torch.logit(model.region_probability(features),eps=1e-5)
            im = cv2.imread(str(ROOT/'train/images'/(n+'.jpg')))
            crops = proposal_crops(im,q,ids,np.arange(len(features)))
            x = torch.from_numpy(crops).cuda()
            vis = torch.cat([model.appearance_logits(p) for p in x.split(256)]) if len(x) else geom
            probs = {w:torch.lerp(geom,vis,w).sigmoid().cpu().numpy() for w in {v[0] for v in opts.values()}}
            sem,pan = stage.annotations(ROOT/'train',n)
            def evaluate(k):
                w,r,a,e = opts[k]
                pred = model.verify(mask,ids,peak,probs[w],r,a,e)
                engine = engines[k]
                row,_ = engine.evaluate_image(pred,sem,pan,engine.annotations[n],n)
                if n in fog: fog_rows[k].append(row)
            list(pool.map(evaluate,opts))
            if i%50==0: print('appearance calibration',i,len(names),flush=True)
    result = {k:stage.summary(e) for k,e in engines.items()}
    for k,r in result.items():
        r['fog_F1'] = stage.fog_metrics(fog_rows[k])
        r['selection_score'] = .75*r['Q']+.15*r['fog_F1']+.10*r['WE_acc']
    eligible = [k for k,r in result.items() if r['mIoU']>=result['base']['mIoU']-.35]
    choice = max(eligible,key=lambda k:result[k]['selection_score'])
    w,r,a,e = opts[choice]
    model.settings.copy_(model.settings.new_tensor([blend,r,a,e]))
    model.appearance_weight.fill_(w)
    stage.atomic_json(OUT/'appearance_calibration_20261127.json',dict(choice=choice,results=result,
                         n=len(names),fog=sum(n in fog for n in names)))
    print('appearance choice',choice,[(k,round(v['Q'],2),round(v['fog_F1'],2)) for k,v in result.items()],flush=True)
    return choice


def wait_for(path):
    while not path.exists():
        time.sleep(4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--validate-only',action='store_true')
    args=ap.parse_args()
    torch.manual_seed(SEED);cv2.setNumThreads(1);torch.set_num_threads(2)
    OUT.mkdir(parents=True,exist_ok=True)
    if not BEST.exists() and not args.validate_only:
        split = json.loads((RUN/'split_20261127.json').read_text())
        x,y = prepare(split['fit'])
        # Keep GPU timing of the primary validation and ablation clean.
        wait_for(RUN/'ablations_20261127.json')
        model = load(stage.BEST)
        for p in model.parameters(): p.requires_grad_(False)
        for p in model.appearance.parameters(): p.requires_grad_(True)
        trained = fit(model,x,y)
        stage.atomic_json(OUT/'appearance_training_20261127.json',trained)
        choice = calibrate(model,split['calibration'])
        save_atomic(dict(state_dict=model.state_dict(),meta=dict(CLASSES=model.CLASSES,PALETTE=model.PALETTE,
                    calibration_choice=choice)),BEST)
        del model,x,y
        torch.cuda.empty_cache()
    stage.RUN = OUT
    stage.validate(load(BEST))


if __name__=='__main__':
    main()
