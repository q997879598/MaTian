"""Resume LaRS predictions one image at a time and validate the official RGB archive."""
import argparse
from io import BytesIO
import json
import os
from pathlib import Path
import time
from zipfile import ZipFile, ZIP_STORED

import cv2
import numpy as np
from PIL import Image
import torch

from dino_maritime_261129 import ROOT, RUN
from evaluate_maritime_261129 import digest
from predict_maritime_261129 import MaritimeInference
from train_maritime_261129 import write_json


def export(model, out, spec, name):
    import fcntl
    out.mkdir(exist_ok=True,parents=True)
    with (out/(name+'_261129.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        return _export(model,out,spec,name)


def _export(model,out,spec,name):
    test = ROOT/'test'
    names=(test/'image_list.txt').read_text().splitlines()
    assert len(names)==len(set(names))==1203
    colors=np.array([[247,195,37],[41,167,224],[90,75,164]],np.uint8)
    cache=out/(name+'_frames_261129')
    cache.mkdir(exist_ok=True)
    identity=cache/'inference_261129.json'
    if identity.exists() and json.loads(identity.read_text())!=spec:
        raise ValueError('Prediction cache belongs to different weights or method')
    write_json(identity,spec)
    dest=out/(name+'_261129.zip')
    manifest=out/'test_manifest_261129.json'
    if manifest.exists() and dest.is_file() and json.loads(manifest.read_text())['sha256']==digest(dest):
        return dest
    sizes={}
    elapsed=[]
    for i,n in enumerate(names,1):
        p=test/'images'/(n+'.jpg')
        with Image.open(p) as src:sizes[n]=src.size
        target=cache/(n+'.png')
        if target.exists():
            with Image.open(target) as im:
                if im.mode!='RGB' or im.size!=sizes[n]:raise ValueError(target)
                im.load()
        else:
            bgr=cv2.imread(str(p))
            torch.cuda.synchronize();tick=time.monotonic()
            mask=model(bgr)
            torch.cuda.synchronize()
            if i>5:elapsed.append(time.monotonic()-tick)
            assert mask.shape==sizes[n][::-1] and mask.min()>=0 and mask.max()<3
            tmp=target.with_suffix('.partial')
            Image.fromarray(colors[mask]).save(tmp,format='PNG',compress_level=3)
            os.replace(tmp,target)
        if i in (1,10) or i%100==0:
            print('blind inference',i,len(names),flush=True)
    tmp=dest.with_suffix('.partial')
    with ZipFile(tmp,'w',ZIP_STORED) as z:
        for n in names:z.write(cache/(n+'.png'),n+'.png')
    with ZipFile(tmp) as z:
        assert z.testzip() is None and z.namelist()==[n+'.png' for n in names]
        for n in names:
            with Image.open(BytesIO(z.read(n+'.png'))) as im:
                assert im.mode=='RGB' and im.size==sizes[n]
                palette=im.getcolors(3)
                if palette is None or not all(rgb in {tuple(x) for x in colors.tolist()} for _,rgb in palette):
                    raise ValueError(n)
    os.replace(tmp,dest)
    write_json(manifest,dict(files=len(names),sha256=digest(dest),model=spec,submitted=False,
                             inference_fps=len(elapsed)/sum(elapsed) if elapsed else None,
                             timed_frames=len(elapsed),hardware=torch.cuda.get_device_name()))
    print('ready',dest,flush=True)
    return dest


if __name__=='__main__':
    cv2.setNumThreads(1);torch.set_num_threads(2)
    decision=json.loads((RUN/'decision_261129.json').read_text())
    net=MaritimeInference()
    export(lambda img:net.predict(img,decision['recommended']), RUN,
           dict(method=decision['recommended'],weights=decision['weights']),'LaRS_test_RGB')
    from backup_maritime_261129 import backup
    backup('ready_resume','已补全上轮因关机中断的盲测推理，验证 1,203 张 RGB 图片及 ZIP。正式隐藏测试尚待提交。')
