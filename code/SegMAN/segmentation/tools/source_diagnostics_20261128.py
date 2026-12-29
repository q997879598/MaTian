"""Audit the training calibration ranking separately for MaSTr and other LaRS frames."""
import json
from pathlib import Path
import cv2
import mmcv
import numpy as np
import torch
from mmcv.utils import import_modules_from_strings
from mmseg.apis import init_segmentor

from cache_evidence_20261127 import ROOT,RUN
from train_scale_refine_20261127 import CFG,BEST,annotations,atomic_json,evaluator,load_cached,summary
from mmseg.models.segmentors.scale_refine_20261127 import candidates

OUT=Path('outputs/segman_b_resume_20261128')


@torch.inference_mode()
def main():
    torch.set_num_threads(2);cv2.setNumThreads(1)
    cfg=mmcv.Config.fromfile(CFG);import_modules_from_strings(**cfg.custom_imports)
    model=init_segmentor(cfg,str(BEST),device='cpu').eval()
    names=json.loads((RUN/'split_20261127.json').read_text())['calibration']
    domains=('mastr','other')
    methods=('three_scale','pixel','locked_region')
    engines={(s,m):evaluator(ROOT/'train') for s in domains for m in methods}
    hist={s:0 for s in domains}
    blend,reject,accept,expand=model.settings.tolist()
    for i,n in enumerate(names,1):
        s='mastr' if n.startswith('mastr_') else 'other'
        hist[s]+=1
        q=load_cached(RUN/'cache_20261127',n)
        masks=model.pixel_masks(torch.from_numpy(q),sorted({0.,1.,blend}))
        ids,peak,features=candidates(q)
        prob=model.region_probability(features).numpy()
        preds=(masks[0.],masks[1.],model.verify(masks[blend],ids,peak,prob,reject,accept,expand))
        sem,pan=annotations(ROOT/'train',n)
        for m,pred in zip(methods,preds):
            e=engines[s,m]
            e.evaluate_image(pred,sem,pan,e.annotations[n],n)
        if i%50==0:print('training domain audit',i,len(names),flush=True)
    results={s:{m:summary(engines[s,m]) for m in methods} for s in domains}
    atomic_json(OUT/'training_source_metrics_20261128.json',dict(frames=hist,results=results))
    print('training domain audit complete',[(s,{m:round(v['Q'],2) for m,v in r.items()}) for s,r in results.items()],flush=True)


if __name__=='__main__':
    main()
