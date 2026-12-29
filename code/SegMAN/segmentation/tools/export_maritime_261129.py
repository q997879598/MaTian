"""Export the locally selected hybrid as a MaCVi LaRS semantic prediction archive."""
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile, ZIP_STORED
import json
import time

import cv2
import numpy as np
from PIL import Image
import torch

from backup_maritime_261129 import backup
from dino_maritime_261129 import ROOT, RUN
from evaluate_maritime_261129 import digest
from predict_maritime_261129 import MaritimeInference
from train_maritime_261129 import write_json


def main():
    model_choice = json.loads((RUN/'decision_261129.json').read_text())
    method = model_choice['recommended']
    if method=='parent':
        print('Retaining submitted baseline #19569.',flush=True)
        return
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    model = MaritimeInference()
    test = ROOT/'test'
    names = (test/'image_list.txt').read_text().splitlines()
    colors = np.array([[247,195,37],[41,167,224],[90,75,164]],np.uint8)
    assert len(names)==len(set(names))==1203
    dest = RUN/'LaRS_test_RGB_261129.zip'
    sizes = {}
    inference_seconds = []
    with NamedTemporaryFile(dir=RUN,delete=False,suffix='_261129.partial') as f:
        tmp = Path(f.name)
    try:
        tic = time.monotonic()
        with ZipFile(tmp,'w',ZIP_STORED) as z:
            for i,n in enumerate(names,1):
                path = test/'images'/(n+'.jpg')
                with Image.open(path) as source:
                    sizes[n] = source.size
                bgr = cv2.imread(str(path))
                if bgr is None:
                    raise OSError(path)
                torch.cuda.synchronize()
                before = time.monotonic()
                mask = model.predict(bgr,method)
                torch.cuda.synchronize()
                if i>5:
                    inference_seconds.append(time.monotonic()-before)
                if mask.shape != sizes[n][::-1] or mask.max()>=3:
                    raise ValueError(n)
                data = BytesIO()
                Image.fromarray(colors[mask]).save(data,format='PNG',compress_level=3)
                z.writestr(n+'.png',data.getvalue())
                if i in (1,10) or i%100==0:
                    print('export',i,len(names),'s/frame',(time.monotonic()-tic)/i,flush=True)
        with ZipFile(tmp) as z:
            assert z.testzip() is None and set(z.namelist())=={n+'.png' for n in names} and len(z.namelist())==len(names)
            for n in names:
                with Image.open(BytesIO(z.read(n+'.png'))) as im:
                    assert im.mode=='RGB' and im.size==sizes[n]
        tmp.replace(dest)
        write_json(RUN/'test_manifest_261129.json',dict(method=method,files=len(names),sha256=digest(dest),
                   inference_fps=len(inference_seconds)/sum(inference_seconds),batch_size=1,
                   timed_frames=len(inference_seconds),hardware=torch.cuda.get_device_name(),
                   weight_hashes=model_choice['weights'],zip_path=str(dest),submitted=False))
        backup('ready','已验证 1,203 张盲测三色 PNG 的尺寸、文件名和 ZIP 校验。预测包 '+str(dest)+'，尚未提交 MaCVi。')
    finally:
        tmp.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
