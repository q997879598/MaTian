from io import BytesIO
from zipfile import ZipFile
import mmcv
from mmcv.utils import import_modules_from_strings
import numpy as np
from PIL import Image
from mmseg.apis import init_segmentor,inference_segmentor
from fit_region_fusion_20261120 import DATA, OUT

if __name__=='__main__':
    cfg=mmcv.Config.fromfile('local_configs/segman/base/segman_b_region_offset_20261120.py')
    import_modules_from_strings(**cfg.custom_imports)
    model=init_segmentor(cfg,str(OUT/'SegMAN_B_region_20261120.pth'))
    dest=OUT/'regionoffset_20261120.zip'
    val=DATA/'val'
    names=(val/'image_list.txt').read_text().splitlines()
    with ZipFile(dest.with_suffix('.partial'),'w') as z:
        for n in names:
            pred=inference_segmentor(model,str(val/'images'/(n+'.jpg')))[0]
            buf=BytesIO()
            Image.fromarray(np.uint8(pred)).save(buf,format='PNG')
            z.writestr(n+'.png',buf.getvalue())
    with ZipFile(dest.with_suffix('.partial')) as z:assert z.testzip() is None and len(z.namelist())==len(names)
    dest.with_suffix('.partial').replace(dest)
