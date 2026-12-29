"""Package the predeclared learned-pixel ablation and verify the standalone checkpoint."""
from pathlib import Path
import json

import cv2
import mmcv
import torch
from mmcv.utils import import_modules_from_strings
from mmseg.apis import init_segmentor
from train_dynamic_detail_20261124 import save_atomic
from train_scale_refine_20261127 import BEST as SOURCE, RUN as ORIGINAL, atomic_json
import train_context_refine_20261128 as evaluate

OUT=Path('outputs/segman_b_pixel_maritime_20261128')
CFG='local_configs/segman/base/segman_b_pixel_maritime_20261128.py'
BEST=OUT/'best_pixel_maritime_20261128.pth'


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    torch.manual_seed(20261127);torch.set_num_threads(2);cv2.setNumThreads(1)
    cfg=mmcv.Config.fromfile(CFG)
    import_modules_from_strings(**cfg.custom_imports)
    if not BEST.is_file():
        source=torch.load(SOURCE,map_location='cpu')
        model=init_segmentor(cfg,device='cpu')
        state={k:source['state_dict'][k] for k in model.state_dict()}
        model.load_state_dict(state,strict=True)
        save_atomic(dict(state_dict=state,meta=dict(source=str(SOURCE),variant='pixel_only',
                    CLASSES=source['meta']['CLASSES'],PALETTE=source['meta']['PALETTE'])),BEST)
        del source,model,state
    evaluate.OUT=OUT
    evaluate.validate(init_segmentor(cfg,str(BEST)).eval())
    expected=json.loads((ORIGINAL/'ablations_20261128.json').read_text())['methods']['pixel_only']
    got=json.loads((OUT/'validation_20261128.json').read_text())
    diffs={s:{k:got[s][k]-expected[s][k] for k in ('TP','FP','FN','Q','F1','WE_acc','mIoU')} for s in ['all','fog']}
    for part,info in diffs.items():
        if any(info[k]!=0 for k in ('TP','FP','FN')) or max(abs(info[k]) for k in ('Q','mIoU','WE_acc')) > .02:
            raise ValueError(f'Standalone validation and predeclared ablation disagree: {diffs}')
    atomic_json(OUT/'replay_20261128.json',dict(frames=got['frames'],differences=diffs))
    print('pixel ablation independently verified',diffs,flush=True)


if __name__=='__main__':
    main()
