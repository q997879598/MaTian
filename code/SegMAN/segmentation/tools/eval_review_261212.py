"""Select a fixed operating point on train data. Validate against replayed #19580."""
from collections import Counter, defaultdict
import csv
import fcntl
import json
import os
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from archive_native_261129 import fingerprint
from archive_review_261212 import snapshot
from cache_review_261212 import CACHE, DEST, ROOT, RUN, frames, ReviewEvidence
from eval_dynamic_detail_20261124 import evaluator, fog_names
from eval_native_261129 import paired_ci
from maritime_data_261129 import group
from review_head_261212 import BEST, POLICIES, ReviewHead, confidence, inputs, refine
from train_maritime_261129 import china_time, write_json
from train_native_261129 import score
from train_scale_refine_20261127 import annotations


def run_split(model, split, names, methods):
    root = ROOT/split
    engines = {m:evaluator(root) for m in methods}
    fog = fog_names(root)
    fog_engines = {m:evaluator(root) for m in methods}
    scene = {Path(a['file_name']).stem:a['labels']['scene_type']
             for a in json.loads((root/'image_annotations.json').read_text())['annotations']}
    scenes = {m:defaultdict(Counter) for m in methods}
    rows = []
    fallback = None
    start = time.monotonic()
    for i, name in enumerate(names,1):
        image = cv2.imread(str(root/'images'/(name+'.jpg')))
        path = CACHE/split/(name+'.npz')
        if path.is_file():
            with np.load(path) as f:
                ev = f['evidence']
        else:
            if fallback is None:
                fallback = ReviewEvidence()
            ev = fallback.evidence(image)
        prob = confidence(model, inputs(image,ev))
        if not np.isfinite(prob).all() or prob.shape != ev.shape[1:]:
            raise ValueError('Bad review prediction '+name)
        sem,pan = annotations(root,name)
        for m,e in engines.items():
            mask = refine(ev,prob,m)
            frame,_ = e.evaluate_image(mask,sem,pan,e.annotations[name],name)
            if name in fog:
                fog_engines[m].evaluate_image(mask,sem,pan,e.annotations[name],name)
            counts = {k:int(frame[k]) for k in ('TP','FP','FN')}
            rows.append(dict(image=name,video=group(name),fog=name in fog,scene=scene[name],method=m,**counts))
            scenes[m][str(scene[name])].update(counts)
        if i % 20 == 0 or i in (1,len(names)):
            print(split,i,len(names),round(time.monotonic()-start,1),flush=True)
    result = {m:score(e) for m,e in engines.items()}
    fog_result = {m:score(e) for m,e in fog_engines.items()} if fog.intersection(names) else {}
    return result, fog_result, rows, scenes


def safe(a,b):
    return bool(b['FP']<a['FP'] and b['Q']>a['Q'] and
                all(b[k]>=a[k] for k in ('Re','tiny_Re','F1','Pr','WE_acc','mIoU')))


def verify(ref, actual):
    for key in ('TP','FP','FN','size_TP_FP_FN'):
        if ref[key]!=actual[key]:
            raise ValueError(f'Reference replay mismatch {key}: {ref[key]} != {actual[key]}')
    if abs(ref['Q']-actual['Q'])>.0001:
        raise ValueError('Reference replay differs in Q')


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    done = DEST/'train_done_261212.json'
    while not done.exists():
        pid = int((DEST/'train_261212.pid').read_text())
        proc = Path(f'/proc/{pid}/stat')
        if not proc.exists() or proc.read_text().split()[2]=='Z':
            if not done.exists():
                raise RuntimeError('Training exited before completion, see train_261212.log')
            break
        time.sleep(10)
    if json.loads(done.read_text())['weights'] != fingerprint(BEST):
        raise ValueError('Trained checkpoint mismatch')
    model = ReviewHead()
    model.load_state_dict(torch.load(BEST, map_location='cpu', weights_only=True))
    model.cuda().eval()
    split = frames()
    cal,_,_,_ = run_split(model,'train',split['train'],['reference',*POLICIES])
    verify(json.loads((RUN/'supported_zoom_calibration_261129.json').read_text())['scores']['confirmed60'],cal['reference'])
    acceptable = [k for k in POLICIES if safe(cal['reference'],cal[k])]
    def merit(m):
        d = cal[m]
        return d['Q'] + .25*d['WE_acc'] + .1*d['tiny_F1']
    candidate = max(acceptable or list(POLICIES),key=merit)
    write_json(DEST/'calibration_261212.json',dict(frames=len(split['train']),calibration=cal,
               eligible=acceptable,selected=candidate,settings=POLICIES))
    print('frozen candidate',candidate,'eligible',acceptable,flush=True)
    val,fog,rows,scenes = run_split(model,'val',split['val'],['reference',candidate])
    expected = json.loads((RUN/'supported_zoom_validation_261129.json').read_text())
    verify(expected['validation']['confirmed60'],val['reference'])
    verify(expected['fog']['confirmed60'],fog['reference'])
    with (DEST/'frames_261212.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    ci=paired_ci(rows,['reference',candidate])
    a,b = val['reference'],val[candidate]
    fog_ok=all(fog[candidate][k]>=fog['reference'][k] for k in ('Q','Re','tiny_Re'))
    promote=bool(acceptable and safe(a,b) and fog_ok)
    result=dict(reference=19580,validation=val,fog=fog,by_scene=scenes,
                frames=len(split['val']),fog_frames=sum(r['fog'] and r['method']=='reference' for r in rows),
                paired_video_bootstrap=ci,candidate=candidate,
                recommended=candidate if promote else 'reference',eligible=promote,
                official_score=None,finished=china_time().isoformat(),
                checks=dict(calibration_pass=bool(acceptable),validation_pass=safe(a,b),fog_pass=bool(fog_ok)))
    write_json(DEST/'decision_261212.json',result)
    msg=(f'单图复核头训练及验证完成。LaRS 198 张验证 Q {a["Q"]:.3f} 至 {b["Q"]:.3f}，'
         f'误报 {a["FP"]} 至 {b["FP"]}，漏检 {a["FN"]} 至 {b["FN"]}，'
         f'水边界 {a["WE_acc"]:.2f} 至 {b["WE_acc"]:.2f}，推荐 {result["recommended"]}，未提交隐藏测试')
    print(msg,flush=True)
    snapshot(msg)
    print('complete',china_time().isoformat(),flush=True)


if __name__=='__main__':
    with (DEST/'eval_261212.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
