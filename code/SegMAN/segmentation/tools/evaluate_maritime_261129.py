"""Choose fusion on training-only sequences, compare frozen choice on official validation."""
from collections import Counter, defaultdict
from datetime import timedelta
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from dino_maritime_261129 import EXPERT, PARENT, PRETRAIN, ROOT, RUN
from maritime_data_261129 import source
from predict_maritime_261129 import MaritimeInference
from eval_dynamic_detail_20261124 import evaluator, fog_names
from train_scale_refine_20261127 import annotations, summary
from train_maritime_261129 import china_time, write_json
from backup_maritime_261129 import backup


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()


def score(model, split, names, methods, fog_groups=False):
    root = ROOT/split
    engines = {k:evaluator(root) for k in methods}
    fog = fog_names(root)
    fog_engines = {k:evaluator(root) for k in methods} if fog_groups else {}
    by_source = {k:defaultdict(Counter) for k in methods}
    begin = time.monotonic()
    for i,n in enumerate(names,1):
        ev = model.evidence(root/'images'/(n+'.jpg'))
        sem,pan = annotations(root,n)
        for k,e in engines.items():
            mask = model.mask(*ev,k)
            row,_ = e.evaluate_image(mask,sem,pan,e.annotations[n],n)
            by_source[k][source(n)].update({t:int(row[t]) for t in ('TP','FP','FN')})
            if fog_groups and n in fog:
                f = fog_engines[k]
                f.evaluate_image(mask,sem,pan,f.annotations[n],n)
        if i in (1,5) or i%25 == 0:
            per_frame = (time.monotonic()-begin)/i
            info = dict(stage=split,count=i,total=len(names),seconds_per_frame=per_frame,
                        stage_eta=(china_time()+timedelta(seconds=per_frame*(len(names)-i))).isoformat(timespec='seconds'))
            print(json.dumps(info),flush=True)
            write_json(RUN/'eval_progress_261129.json',info)
    result = {k:dict(all=summary(e),by_source=dict(by_source[k])) for k,e in engines.items()}
    if fog_groups:
        for k,e in engines.items():
            result[k]['fog'] = summary(fog_engines[k])
            counts = np.zeros((5,3),dtype=int)
            for frame in e.maritime_metrics._frame_data:
                for obj in frame['segment_data']:
                    idx = np.searchsorted([16,32,64,128],obj['diagonal'],side='left')
                    counts[idx,('TP','FP','FN').index(obj['type'])] += 1
            result[k]['size_rows_TP_FP_FN'] = counts.tolist()
    return result


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    model = MaritimeInference()
    training = json.loads((RUN/'split_261129.json').read_text())
    hybrids = ['balanced','conservative','rescue']
    cal = score(model,'train',training['calibration'],['parent','expert',*hybrids])
    candidate = max(hybrids,key=lambda k:cal[k]['all']['Q'])
    write_json(RUN/'calibration_261129.json',dict(selected=candidate,methods=cal,
                                                    names=training['calibration']))
    names = (ROOT/'val/image_list.txt').read_text().splitlines()
    assert len(names)==len(set(names))==198
    val = score(model,'val',names,['parent',candidate,'expert'],fog_groups=True)
    expected = json.loads((PARENT.parent/'validation_20261128.json').read_text())['all']
    for key in ('TP','FP','FN'):
        if val['parent']['all'][key] != expected[key]:
            raise ValueError(f'Parent replay differs for {key}: {val["parent"]["all"][key]} vs {expected[key]}')
    write_json(RUN/'validation_261129.json',dict(frames=len(names),fog_frames=len(fog_names(ROOT/'val')),
                                                  selected_on_train=candidate,methods=val))
    gains = {stage:{k:r[candidate]['all'][k]-r['parent']['all'][k] for k in ('Q','Pr','Re','F1','mIoU','WE_acc')}
             for stage,r in [('calibration',cal),('validation',val)]}
    promote = all(gains[s]['Q']>0 for s in gains) and gains['validation']['Re']>0
    choice = candidate if promote else 'parent'
    result = dict(recommended=choice,candidate=candidate,gains=gains,official_score_for_candidate=None,
                  baseline_submission=19569,weights={str(p):digest(p) for p in (PRETRAIN,EXPERT,PARENT)},
                  local_rule='Select highest-Q hybrid on train groups. Advance if Q rises on calibration and validation and validation recall improves.')
    write_json(RUN/'decision_261129.json',result)
    a = val[candidate]['all']
    note = f"本轮完成，训练留出组确定融合方案 {candidate}。198 张验证 Q {a['Q']:.2f}，Pr {a['Pr']:.2f}，Re {a['Re']:.2f}，F1 {a['F1']:.2f}，mIoU {a['mIoU']:.2f}。推荐 {choice}。正式隐藏测试待另行提交。"
    print(note,flush=True)
    backup('finished',note)


if __name__ == '__main__':
    main()
