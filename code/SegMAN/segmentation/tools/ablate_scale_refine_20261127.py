"""Evaluate predeclared fusion ablations after locking the training-set checkpoint."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from mmcv.parallel import collate, scatter
from mmseg.apis.inference import LoadImage
from mmseg.datasets.pipelines import Compose

from cache_evidence_20261127 import ROOT, RUN
from eval_dynamic_detail_20261124 import evaluator, fog_names
from mmseg.models.segmentors.scale_refine_20261127 import candidates, scale_evidence
from train_scale_refine_20261127 import BEST, annotations, atomic_json, load_model, summary


@torch.inference_mode()
def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    model = load_model(BEST)
    pipeline = Compose([LoadImage()] + model.cfg.data.test.pipeline[1:])
    root = ROOT / 'val'
    fog = fog_names(root)
    names = (root / 'image_list.txt').read_text().splitlines()
    methods = ('mean_four', 'pixel_only', 'region_only', 'full')
    engines = {m: (evaluator(root), evaluator(root)) for m in methods}
    blend, reject, accept, expansion = model.settings.tolist()
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i, n in enumerate(names, 1):
            sample = pipeline(dict(img=str(root / 'images' / (n + '.jpg'))))
            batch = scatter(collate([sample], samples_per_gpu=1), [torch.device('cuda:0')])[0]
            q = scale_evidence(model, batch['img'], batch['img_metas'])
            mean_four = q[:,:3].sum(0, dtype=torch.int32).argmax(0).byte().cpu().numpy()
            pixel = model.pixel_masks(q, [blend])[blend]
            ids, peak, rows = candidates(q.cpu().numpy())
            prob = model.region_probability(rows).cpu().numpy()
            region = model.verify(mean_four, ids, peak, prob, reject, accept, expansion)
            full = model.verify(pixel, ids, peak, prob, reject, accept, expansion)
            sem, pan = annotations(root, n)
            def score(item):
                method, pred = item
                all_engine, fog_engine = engines[method]
                all_engine.evaluate_image(pred, sem, pan, all_engine.annotations[n], n)
                if n in fog:
                    fog_engine.evaluate_image(pred, sem, pan, fog_engine.annotations[n], n)
            list(pool.map(score, zip(methods, [mean_four, pixel, region, full])))
            if i%50 == 0:
                print('ablation', i, len(names), flush=True)
    results = {m: dict(all=summary(e[0]), fog=summary(e[1])) for m,e in engines.items()}
    # The independent normal-entry validation must agree with this shared-forward ablation.
    official = json.loads((RUN / 'validation_20261127.json').read_text())
    for subset in ('all','fog'):
        for key in ('TP','FP','FN','mIoU','Q','WE_acc'):
            if abs(results['full'][subset][key] - official[subset][key]) > 1e-8:
                raise RuntimeError(f'Full-model replay mismatch in {subset} {key}')
    atomic_json(RUN / 'ablations_20261127.json', results)
    print('ablation complete', [(m,round(v['all']['Q'],2)) for m,v in results.items()],flush=True)


if __name__ == '__main__':
    main()
