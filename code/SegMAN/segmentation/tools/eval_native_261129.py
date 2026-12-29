"""Freeze the fusion choice on separate training videos; paired full, fog and size diagnostics."""
from collections import Counter,defaultdict
import csv
import json
import os
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from dino_maritime_261129 import ROOT,RUN as ANCHOR
from eval_dynamic_detail_20261124 import evaluator,fog_names
from maritime_data_261129 import group,source
from native_expert_261129 import BEST,PRETRAIN,RUN
from native_inference_261129 import NativeEnsemble
from train_maritime_261129 import write_json
from train_native_261129 import score
from train_scale_refine_20261127 import annotations
from archive_native_261129 import fingerprint


def evaluate(net,split,names,methods,save_frames=False):
    root=ROOT/split
    engines={k:evaluator(root) for k in methods}
    fog_engines={k:evaluator(root) for k in methods} if save_frames else {}
    fog=fog_names(root);rows=[]
    conditions={Path(a['file_name']).stem:a['labels'] for a in json.loads((root/'image_annotations.json').read_text())['annotations']}
    source_counts={k:defaultdict(Counter) for k in methods}
    tick=time.monotonic()
    for i,n in enumerate(names,1):
        evidence=net.evidence(root/'images'/(n+'.jpg'))
        sem,pan=annotations(root,n)
        for k,setting in methods.items():
            pred=net.mask(evidence,*setting)
            e=engines[k]
            frame,_=e.evaluate_image(pred,sem,pan,e.annotations[n],n)
            if save_frames and n in fog:
                fe=fog_engines[k];fe.evaluate_image(pred,sem,pan,fe.annotations[n],n)
            counts={key:int(frame[key]) for key in ['TP','FP','FN']}
            for key in [source(n)]+(['heavy_reflections'] if conditions[n]['reflections']=='heavy' else []):
                source_counts[k][key].update(counts)
            rows.append(dict(image=n,video=group(n),method=k,fog=n in fog,**counts))
        if i==1 or i%30==0:print('score',split,i,len(names),round((time.monotonic()-tick)/i,3),'s/frame',flush=True)
    result={k:dict(all=score(e),by_source=dict(source_counts[k])) for k,e in engines.items()}
    if save_frames:
        for k,e in fog_engines.items():result[k]['fog']=score(e)
        p=RUN/'validation_frames_261129.csv';tmp=p.with_suffix('.partial')
        with tmp.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        os.replace(tmp,p)
    return result,rows


def paired_ci(rows,methods):
    groups=defaultdict(lambda:np.zeros((2,3),dtype=int))
    for row in rows:
        if row['method'] in methods:
            groups[row['video']][methods.index(row['method'])]+=[row[m] for m in ['TP','FP','FN']]
    arr=np.stack(list(groups.values()))
    rng=np.random.default_rng(261129)
    vals=[]
    for _ in range(20):
        data=arr[rng.integers(len(arr),size=(100,len(arr)))].sum(1)
        tp,fp,fn=np.moveaxis(data,-1,0)
        f=200*tp/np.maximum(1,2*tp+fp+fn)
        vals.extend((f[:,1]-f[:,0]).tolist())
    return {'video_groups':len(groups),'replicates':len(vals),'F1_delta_95pct':np.percentile(vals,[2.5,97.5]).tolist()}


def main():
    cv2.setNumThreads(1);torch.set_num_threads(2)
    split=json.loads((RUN/'split_native_261129.json').read_text())
    assert not set(map(group,split['fit'])) & (set(map(group,split['probe'])) | set(map(group,split['fusion'])))
    assert not set(map(group,split['probe'])) & set(map(group,split['fusion']))
    net=NativeEnsemble()
    # Only training calibration labels choose mixture strength; no extra inference views.
    opts={'anchor':(0.,False,1.),'large_only':(1.,False,1.)}
    hybrids={}
    for alpha in (.35,.55,.75):
        for strength in (.60,1.):
            name=f'mix{round(100*alpha)}_detail{round(100*strength)}'
            hybrids[name]=(alpha,False,strength)
    opts.update(hybrids)
    cal,_=evaluate(net,'train',split['fusion'],opts)
    candidate=max(hybrids,key=lambda n:cal[n]['all']['selection'])
    alpha,_,strength=hybrids[candidate]
    write_json(RUN/'fusion_calibration_261129.json',dict(methods=cal,candidate=candidate,alpha=alpha,
                  refinement_strength=strength,source_counts=dict(Counter(map(source,split['fusion']))),frames=len(split['fusion'])))
    names=(ROOT/'val/image_list.txt').read_text().splitlines()
    assert len(names)==len(set(names))==198
    methods={'anchor':(0.,False,1.),'coarse_ablation':(alpha,True,0.),'native_hybrid':(alpha,False,strength),
             'large_only':(1.,False,1.)}
    if strength!=1.:methods['full_residual']=(alpha,False,1.)
    val,rows=evaluate(net,'val',names,methods,True)
    old=json.loads((ANCHOR/'validation_261129.json').read_text())['methods']['balanced']['all']
    for k in ('TP','FP','FN'):
        if old[k]!=val['anchor']['all'][k]:raise ValueError(f'Anchor replay differs on {k}')
    a=val['anchor']['all'];b=val['native_hybrid']['all']
    paired=paired_ci(rows,['anchor','native_hybrid'])
    write_json(RUN/'validation_native_261129.json',dict(frames=198,fog_frames=len(fog_names(ROOT/'val')),
               candidate=candidate,alpha=alpha,refinement_strength=strength,methods=val,paired_video_bootstrap=paired))
    wins=(cal[candidate]['all']['selection']>cal['anchor']['all']['selection'] and
          b['Q']>a['Q'] and b['tiny_F1']>=a['tiny_F1'] and b['tiny_Re']>=a['tiny_Re'] and b['WE_acc']>=a['WE_acc']-.5)
    selection=dict(candidate_alpha=alpha,refinement_strength=strength,recommended_alpha=alpha if wins else 0.,
                   baseline='SegMAN + DINOv2-B balanced (previous validation Q 84.85)',promote=bool(wins),
                   official_candidate_score=None,weights={str(p):fingerprint(p) for p in [PRETRAIN,BEST]},
                   original_weight_hashes=json.loads((ANCHOR/'decision_261129.json').read_text())['weights'],
                   gates='Calibration composite, higher validation Q, non-decreasing <=16px recall and F1, WE drop <=0.5',
                   validation_gains={k:b[k]-a[k] for k in ['Q','Pr','Re','F1','mIoU','WE_acc','tiny_F1','tiny_Re']})
    write_json(RUN/'decision_native_261129.json',selection)
    print('native results',json.dumps(selection['validation_gains']), 'promote',wins,flush=True)


if __name__=='__main__':
    main()
