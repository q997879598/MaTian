"""Replay all four ablations through the normal MMSeg entry and compare masks exactly."""
import json
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import cv2
import numpy as np
import torch
from mmseg.apis import inference_segmentor
from mmseg.models.segmentors import scale_refine_20261127 as arch

from cache_evidence_20261127 import ROOT, RUN, SEED
from eval_dynamic_detail_20261124 import evaluator, fog_names
from train_scale_refine_20261127 import BEST, annotations, atomic_json, load_model, summary


@torch.inference_mode()
def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    model = load_model(BEST)
    root = ROOT/'val'
    fog = fog_names(root)
    names = (root/'image_list.txt').read_text().splitlines()
    engines = {key:(evaluator(root),evaluator(root)) for key in
               ('mean_four','pixel_only','region_only','full')}
    original = arch.scale_evidence
    captured = []
    def capture(*args):
        q = original(*args)
        captured.append(q)
        return q
    blend,reject,accept,expand = model.settings.tolist()
    with patch.object(arch,'scale_evidence',capture), ThreadPoolExecutor(max_workers=3) as pool:
        for i,n in enumerate(names,1):
            full = inference_segmentor(model,str(root/'images'/(n+'.jpg')))[0]
            q, = captured
            captured.clear()
            mean = q[:,:3].sum(0,dtype=torch.int32).argmax(0).byte().cpu().numpy()
            pixels = model.pixel_masks(q,sorted({1.,blend}))
            ids,peak,features = arch.candidates(q.cpu().numpy())
            prob = model.region_probability(features).cpu().numpy()
            def verify(mask):
                return model.verify(mask,ids,peak,prob,reject,accept,expand)
            if not np.array_equal(verify(pixels[blend]),full):
                raise RuntimeError('Pixel-level replay differs on '+n)
            sem,pan = annotations(root,n)
            def score(item):
                key,pred = item
                a,b = engines[key]
                a.evaluate_image(pred,sem,pan,a.annotations[n],n)
                if n in fog:
                    b.evaluate_image(pred,sem,pan,b.annotations[n],n)
            masks=dict(mean_four=mean,pixel_only=pixels[1.],region_only=verify(mean),full=full)
            list(pool.map(score,masks.items()))
            if i%40==0:print('ablation',i,len(names),flush=True)
    res={k:dict(all=summary(a),fog=summary(b)) for k,(a,b) in engines.items()}
    official=json.loads((RUN/'validation_20261127.json').read_text())
    diffs={s:{k:res['full'][s][k]-official[s][k] for k in ('TP','FN','FP','mIoU','F1','Q','WE_acc')} for s in ('all','fog')}
    atomic_json(RUN/'ablations_20261128.json',dict(methods=res,replay_equal_frames=len(names),across_run_deltas=diffs))
    print('ablations complete',[(k,round(v['all']['Q'],3)) for k,v in res.items()],diffs,flush=True)


if __name__=='__main__':
    main()
