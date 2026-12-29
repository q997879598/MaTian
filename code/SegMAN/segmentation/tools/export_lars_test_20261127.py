"""Export and verify the color-coded PNG archive required by the LaRS semantic track."""
import argparse
import hashlib
import json
import os
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile, ZIP_STORED

import cv2
import mmcv
import numpy as np
import torch
from mmcv.utils import import_modules_from_strings
from mmseg.apis import inference_segmentor, init_segmentor
from PIL import Image

from cache_evidence_20261127 import ROOT, RUN
from train_scale_refine_20261127 import BEST, CFG, atomic_json


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):
            h.update(block)
    return h.hexdigest()


@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--config', default=CFG)
    ap.add_argument('--checkpoint',type=Path,default=BEST)
    ap.add_argument('--out-dir',type=Path,default=RUN)
    args=ap.parse_args()
    args.out_dir.mkdir(parents=True,exist_ok=True)
    dest=args.out_dir/'LaRS_test_RGB_20261127.zip'
    if dest.exists():
        raise FileExistsError(f'Archive already exists: {dest}')
    cv2.setNumThreads(1);torch.set_num_threads(2)
    cfg=mmcv.Config.fromfile(args.config)
    import_modules_from_strings(**cfg.custom_imports)
    model=init_segmentor(cfg,str(args.checkpoint)).eval()
    root=ROOT/'test'
    names=(root/'image_list.txt').read_text().splitlines()
    assert len(names)==len(set(names))==1203
    colors=np.asarray([[247,195,37],[41,167,224],[90,75,164]],dtype=np.uint8)
    shapes={}
    with NamedTemporaryFile(dir=args.out_dir,suffix='_20261127.partial',delete=False) as f:
        tmp=Path(f.name)
    try:
        with ZipFile(tmp,'w',compression=ZIP_STORED) as z:
            for i,n in enumerate(names,1):
                path=root/'images'/(n+'.jpg')
                with Image.open(path) as im:shapes[n]=im.size
                mask=inference_segmentor(model,str(path))[0]
                assert mask.shape==shapes[n][::-1] and mask.min()>=0 and mask.max()<3
                data=BytesIO()
                Image.fromarray(colors[mask]).save(data,format='PNG',compress_level=3)
                z.writestr(n+'.png',data.getvalue())
                if i%150==0:print('test inference',i,len(names),flush=True)
        with ZipFile(tmp) as z:
            assert z.testzip() is None
            assert len(z.namelist())==len(names) and set(z.namelist())=={n+'.png' for n in names}
            for n in names:
                with Image.open(BytesIO(z.read(n+'.png'))) as im:
                    assert im.mode=='RGB' and im.size==shapes[n]
        checksum=digest(tmp)
        os.replace(tmp,dest)
        atomic_json(args.out_dir/'test_manifest_20261127.json',
                    dict(files=len(names),bytes=dest.stat().st_size,sha256=checksum,
                         checkpoint=str(args.checkpoint),weights_sha256=digest(args.checkpoint),
                         status='exported; no official test score'))
        print('export verified',dest,len(names),checksum,flush=True)
    finally:
        if tmp.exists():tmp.unlink()


if __name__=='__main__':
    main()
