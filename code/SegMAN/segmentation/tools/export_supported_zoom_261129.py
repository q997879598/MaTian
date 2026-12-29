"""Export the experimentally validated candidate and pack identical PNG bytes for MaCVi."""
import json
import os
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
import torch

from archive_native_261129 import archive, fingerprint
from export_resumable_261129 import export
from native_expert_261129 import RUN
from supported_zoom_261129 import SupportedZoom
from train_maritime_261129 import write_json


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    prior = json.loads((RUN / 'coarse_blind_manifest_261129.json').read_text())
    cal = json.loads((RUN / 'supported_zoom_calibration_261129.json').read_text())
    val = json.loads((RUN / 'supported_zoom_validation_261129.json').read_text())
    method = val['candidate']
    if method != cal['chosen'] or method != 'confirmed60' or val['baseline_submission'] != 19573:
        raise ValueError('Unexpected candidate or baseline')
    for p, digest in prior['model']['weights'].items():
        if fingerprint(Path(p)) != digest:
            raise ValueError(p)
    code = {p:fingerprint(Path('tools')/p) for p in ('water_zoom_261129.py','supported_zoom_261129.py')}
    spec = dict(method=method, baseline=prior['model'], source_sha256=code,
                validation_Q=val['validation'][method]['Q'], eligible=val['supported'],
                status='experimental candidate; hidden score unknown')
    out = RUN/'blind_supported_zoom_261129'
    model = SupportedZoom()
    src = export(lambda img:model.predict(img,method), out, spec, 'LaRS_supported_zoom')
    dest = out/'LaRS_SegMAN_Zoom_Q88_64_261129.zip'
    tmp = dest.with_suffix('.partial')
    with ZipFile(src) as original:
        with ZipFile(tmp,'w',ZIP_DEFLATED,compresslevel=9) as z:
            for entry in original.namelist():
                z.writestr(entry, original.read(entry))
        with ZipFile(tmp) as z:
            if (len(z.infolist()) != 1203 or z.namelist()!=original.namelist() or z.testzip()
                    or any(z.read(n)!=original.read(n) for n in original.namelist())):
                raise ValueError('Compressed upload package differs from verified predictions')
    os.replace(tmp,dest)
    result = json.loads((out/'test_manifest_261129.json').read_text())
    result.update(path=str(dest),compact_sha256=fingerprint(dest),bytes=dest.stat().st_size)
    write_json(RUN/'supported_zoom_blind_manifest_261129.json', result)
    archive('supportedzoomready',f'冲前三候选 {method} 的 1203 张 RGB 测试预测已校验并打包于 {dest}，'
            f'校验和 {result["compact_sha256"]}。隐藏测试分待官方评测。')
    print('compact ready', dest, result['compact_sha256'], flush=True)


if __name__=='__main__':
    main()
