"""Choose a cutoff on held-out training sequences, then score unchanged validation protocols."""
import argparse
from collections import defaultdict
from datetime import datetime
import json
from pathlib import Path
import sys
import time

import cv2
import mmcv
from mmcv.parallel import collate,scatter
from mmcv.utils import import_modules_from_strings
import numpy as np
from PIL import Image
import torch
from mmseg.apis import init_segmentor,inference_segmentor
from mmseg.apis.inference import LoadImage
from mmseg.datasets.pipelines import Compose
from train_dynamic_detail_20261124 import OUT,ROOT,SEED,load_model,save_atomic

VENDOR=OUT/'lars_evaluator'
sys.path.insert(0,str(VENDOR.resolve()))
from lars_eval import SemanticEvaluator,get_cfg


def evaluator(root):
    cfg=get_cfg(str(VENDOR/'configs/v1.0.0/lars_val_semantic_lbl.yaml')).clone()
    cfg.defrost()
    cfg.PATHS.DATASET_ROOT=str(root.resolve())
    cfg.freeze()
    return SemanticEvaluator(cfg)


def fog_names(root):
    rows=json.loads((root/'image_annotations.json').read_text())['annotations']
    return {Path(row['file_name']).stem for row in rows if row['labels']['special']['fog']}


def calibration_sample():
    root=ROOT/'train'
    pool=json.loads((OUT/'split_20261124.json').read_text())['calibration_pool']
    raw=json.loads((root/'panoptic_annotations.json').read_text())['annotations']
    dynamic={Path(r['file_name']).stem for r in raw if any(s['category_id']>=11 and
             not s.get('iscrowd') for s in r['segments_info'])}
    fog=fog_names(root)
    rng=np.random.default_rng(SEED)
    bins=defaultdict(list)
    for n in pool:
        bins[(n in fog,n in dynamic)].append(n)
    return sorted(n for group in bins.values() for n in
                  rng.choice(sorted(group),min(len(group),16),replace=False).tolist())


def parts(model,pipe,p):
    data=collate([pipe(dict(img=str(p)))],samples_per_gpu=1)
    batch=scatter(data,[torch.device('cuda:0')])[0]
    base,score=model.predict_parts(batch['img'],batch['img_metas'])
    return base.byte().cpu().numpy(),score.cpu().numpy()


def combine(base,score,cutoff):
    pred=base.copy()
    pred[(base==1)&(score>=cutoff)]=0
    return pred


def score_val(method):
    root=ROOT/'val'
    fog=fog_names(root)
    for part in ('all','fog'):
        engine=evaluator(root)
        if part=='fog':
            engine.image_list=[x for x in engine.image_list if x in fog]
        engine.evaluate(str(OUT/'predictions'/method),str(OUT/'scores'/method/part),method+' '+part)
        record=json.loads((OUT/'scores'/method/part/'summary.json').read_text())
        print('RESULT',method,part,{k:round(record[k],3) for k in ('mIoU','F1','Q','TP','FP','FN')},flush=True)


@torch.no_grad()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--train-pid',type=int)
    args=ap.parse_args()
    cv2.setNumThreads(1)
    trained=OUT/'trained_20261124.pth'
    while not trained.exists():
        if not args.train_pid or not Path('/proc',str(args.train_pid)).exists():
            raise RuntimeError('Training exited without final checkpoint')
        time.sleep(5)
    model=load_model(trained)
    pipe=Compose([LoadImage()]+model.cfg.data.test.pipeline[1:])
    root=ROOT/'train'
    calibrated=OUT/'SegMAN_B_dynamic_detail_20261124.pth'
    if not calibrated.exists():
        names=calibration_sample()
        cutoffs=(.5,.7,.85,.95,1.01)
        engines={c:evaluator(root) for c in cutoffs}
        start=time.monotonic()
        for i,n in enumerate(names,1):
            base,score=parts(model,pipe,root/'images'/(n+'.jpg'))
            sem=np.array(Image.open(root/'semantic_masks'/(n+'.png')))
            pan=np.array(Image.open(root/'panoptic_masks'/(n+'.png')).convert('RGB'))
            for c,e in engines.items():
                e.evaluate_image(combine(base,score,c),sem,pan,e.annotations[n],n)
            if i==1 or i%10==0:
                print('calibration',i,len(names),'elapsed',round(time.monotonic()-start,1),flush=True)
        ranking={c:e.maritime_metrics.summary() for c,e in engines.items()}
        chosen=max(cutoffs,key=lambda c:(ranking[c]['F1'],c))
        model.dynamic_cutoff.fill_(chosen)
        (OUT/'calibration_20261124.json').write_text(json.dumps(dict(frames=names,metrics=ranking,chosen=chosen),indent=2))
        save_atomic(dict(state_dict=model.state_dict(),meta=dict(CLASSES=model.CLASSES,PALETTE=model.PALETTE)),calibrated)
        print('cutoff',chosen,'training-calibration F1',{c:round(v['F1'],2) for c,v in ranking.items()},flush=True)
    model=load_model(calibrated)
    root=ROOT/'val'
    names=(root/'image_list.txt').read_text().splitlines()
    assert len(names)==198
    directory=OUT/'predictions'/'dynamic'
    directory.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    for i,n in enumerate(names,1):
        p=directory/(n+'.png')
        if not p.exists():
            mask=inference_segmentor(model,str(root/'images'/(n+'.jpg')))[0]
            tmp=p.with_suffix('.partial')
            Image.fromarray(mask.astype('uint8')).save(tmp,format='PNG')
            tmp.replace(p)
        if i in (1,10) or i%50==0:
            print('validation',i,len(names),'elapsed',round(time.monotonic()-start,1),flush=True)
    score_val('dynamic')
    del model
    torch.cuda.empty_cache()
    cfg=mmcv.Config.fromfile('local_configs/segman/base/segman_b_lars_base_20261119.py')
    import_modules_from_strings(**cfg.custom_imports)
    cfg.data.test.pipeline[1]['img_scale']=[(512,384),(768,576),(1280,960)]
    weights='outputs/segman_b_matian_control_20261120/best_mIoU_iter_1200.pth'
    baseline=init_segmentor(cfg,weights)
    directory=OUT/'predictions'/'control3'
    directory.mkdir(parents=True,exist_ok=True)
    for n in names:
        p=directory/(n+'.png')
        if not p.exists():
            mask=inference_segmentor(baseline,str(root/'images'/(n+'.jpg')))[0]
            tmp=p.with_suffix('.partial')
            Image.fromarray(mask.astype('uint8')).save(tmp,format='PNG')
            tmp.replace(p)
    score_val('control3')
    print('evaluation complete',datetime.now(),flush=True)


if __name__=='__main__':
    main()
