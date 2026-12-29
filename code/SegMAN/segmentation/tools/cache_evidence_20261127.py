"""Cache four SegMAN scale predictions for fitting on the official training split."""
import argparse
import json
import os
import random
from collections import defaultdict
from pathlib import Path
import tempfile

import cv2
import mmcv
import numpy as np
import torch
from mmcv.parallel import collate, scatter
from mmcv.utils import import_modules_from_strings
from mmseg.apis import init_segmentor
from mmseg.apis.inference import LoadImage
from mmseg.datasets.pipelines import Compose
from torch.nn import functional as F

ROOT = Path('data/LaRS_20261119')
RUN = Path('outputs/segman_b_scale_refine_20261127')
PARENT = Path('outputs/segman_b_joint_maritime_20261124/joint/best_20261124.pth')
CONFIG = 'local_configs/segman/base/segman_b_joint_maritime_20261124.py'
SCALES = [(512, 384), (768, 576), (1280, 960), (1664, 1248)]
SEED = 20261127


def make_split():
    root = ROOT / 'train'
    old = json.loads(Path('outputs/segman_b_dynamic_detail_20261124/split_20261124.json').read_text())
    ann = json.loads((root / 'panoptic_annotations.json').read_text())
    things = {c['id'] for c in ann['categories'] if c['isthing']}
    positives = {Path(a['file_name']).stem for a in ann['annotations']
                 if any(s['category_id'] in things and not s.get('iscrowd') for s in a['segments_info'])}
    flags = json.loads((root / 'image_annotations.json').read_text())['annotations']
    fog = {Path(a['file_name']).stem for a in flags if a['labels']['special']['fog']}
    rng = random.Random(SEED)

    def sample(names, cap):
        bins = defaultdict(list)
        for n in names:
            bins[(n in fog, n in positives, n.startswith('mastr_'))].append(n)
        selected = []
        for group in bins.values():
            rng.shuffle(group)
            selected.extend(group[:cap])
        return sorted(selected)

    result = {'fit': sample(old['fit'], 150), 'calibration': sample(old['calibration_pool'], 66)}
    groups = lambda names: {n.rsplit('_', 1)[0] for n in names}
    assert not groups(result['fit']) & groups(result['calibration'])
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', type=Path, required=True)
    args = ap.parse_args()
    from mmseg.models.segmentors.scale_refine_20261127 import scale_evidence
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    RUN.mkdir(exist_ok=True, parents=True)
    args.cache.mkdir(exist_ok=True, parents=True)
    split = make_split()
    (RUN / 'split_20261127.json').write_text(json.dumps(split, indent=2))
    print('train split only', {k:len(v) for k,v in split.items()}, flush=True)
    cfg = mmcv.Config.fromfile(CONFIG)
    cfg.data.test.pipeline[1]['img_scale'] = SCALES
    import_modules_from_strings(**cfg.custom_imports)
    model = init_segmentor(cfg, str(PARENT)).eval()
    pipeline = Compose([LoadImage()] + cfg.data.test.pipeline[1:])

    for group, names in split.items():
        for i,n in enumerate(names,1):
            path = args.cache / (n+'_20261127.npz')
            if not path.exists():
                data = pipeline(dict(img=str(ROOT/'train'/'images'/(n+'.jpg'))))
                batch = scatter(collate([data],samples_per_gpu=1),[torch.device('cuda:0')])[0]
                with torch.inference_mode():
                    q = scale_evidence(model, batch['img'], batch['img_metas']).cpu().numpy()
                with tempfile.NamedTemporaryFile(dir=args.cache, delete=False, suffix='_20261127.npz') as f:
                    # Weak and saturated evidence occupies large constant areas.
                    import zipfile
                    with zipfile.ZipFile(f,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
                        with z.open('q.npy','w',force_zip64=True) as entry:
                            np.lib.format.write_array(entry,q,allow_pickle=False)
                os.replace(f.name,path)
            if i==1 or i%50==0: print(group,i,len(names),flush=True)
    print('CACHE COMPLETE',flush=True)


if __name__ == '__main__':
    main()
