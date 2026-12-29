"""Use held-out LaRS training groups for selection. Freeze policy before validation."""
import csv
import json
import os
import time
from collections import Counter,defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

from shore_guard_261222 import (HERE, ROOT, BASE, OUT, REFERENCE, RULE, POLICIES, WEIGHTS,
                               region, refine, predict_scores, load_net, is_large)
from archive_native_261129 import fingerprint
from maritime_data_261129 import group

FROZEN = Path('/tmp/segman_review_261212')
CAL = 'train'
VAL = 'val'


def write(path,data):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp = path.with_suffix('.partial')
    tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False))
    os.replace(tmp,path)


def split_plan():
    split = json.loads((BASE/'split_native_261129.json').read_text())
    val = (ROOT/'val/image_list.txt').read_text().splitlines()
    assert len(set(val)) == len(val) == 198 and len(split['fusion']) == 71
    exclude = set(map(group,val))
    fit = [n for n in split['fit'] if group(n) not in exclude]
    cal = [n for n in split['fusion'] if group(n) not in exclude]
    for a,b in ((fit,cal),(fit,val),(cal,val),(fit,split['probe'])):
        if set(map(group,a)) & set(map(group,b)):
            raise RuntimeError('Group overlap')
    if (len(fit),len(cal)) != (2276,63):
        raise RuntimeError('Check LaRS version and grouping before running')
    return dict(fit=fit,cal=cal,val=val,excluded_fit=len(split['fit'])-len(fit),
                excluded_calibration=len(split['fusion'])-len(cal))


def check_teacher():
    model = json.loads((BASE/'supported_zoom_blind_manifest_261129.json').read_text())['model']
    if model['method'] != 'confirmed60':
        raise RuntimeError('Expected #19580')
    for table, folder in ((model['baseline']['weights'],HERE),(model['source_sha256'],HERE/'tools')):
        for p,sha in table.items():
            if fingerprint(folder/p)!=sha:
                raise RuntimeError('Teacher mismatch: '+p)
    return model['baseline']['weights']


def safe(ref,b):
    return (b['FP']<ref['FP'] and b['Q']>ref['Q'] and b['FN']<=ref['FN'] and
            all(b[k]>=ref[k]-1e-9 for k in ('Re','tiny_Re','F1','Pr','WE_acc','mIoU','tiny_F1')))


def fog_safe(ref,b):
    return (b['FP']<=ref['FP'] and b['FN']<=ref['FN'] and
            all(b[k]>=ref[k]-1e-9 for k in ('Re','tiny_Re','Q','WE_acc')))


def check_counts(old, new):
    for key in ('TP','FP','FN','size_TP_FP_FN'):
        if old[key]!=new[key]:
            raise RuntimeError('Reference count mismatch '+key)
    for key in ('Q','mIoU','WE_acc','F1'):
        if abs(old[key]-new[key])>.0001:
            raise RuntimeError('Reference metric mismatch '+key)


def check_mask(ref,mask,reg):
    changed = ref!=mask
    if np.any(changed & ((ref!=0) | (mask!=1) | ~reg[0])):
        raise RuntimeError('Correction outside waterline')
    if changed.any():
        # Verify parent connectivity without relying on the implementation of apply_cut.
        n,cc = cv2.connectedComponents((mask==0).astype(np.uint8),connectivity=8)
        if n!=len(reg[2]):
            raise RuntimeError('Unexpected split or disappearance')
        if np.bincount(reg[1][(cc>0)],minlength=n)[1:].min(initial=1)<1:
            raise RuntimeError('Missing component')
    return int(changed.sum())


def evaluate(part, names, methods, net=None, teacher=None):
    from eval_dynamic_detail_20261124 import evaluator,fog_names
    from train_native_261129 import score
    from train_scale_refine_20261127 import annotations
    root = ROOT/part
    fog = set(names)&fog_names(root)
    labels = {Path(a['file_name']).stem:a['labels']['scene_type'] for a in
              json.loads((root/'image_annotations.json').read_text())['annotations']}
    engines = {m:evaluator(root) for m in methods}
    fe = {m:evaluator(root) for m in methods} if fog else {}
    by_scene = {m:defaultdict(Counter) for m in methods}
    rows=[]
    totals=Counter()
    start=time.monotonic()
    for j,name in enumerate(names,1):
        img_path = root/'images'/(name+'.jpg')
        if teacher is None:
            # CPU replay only. The GPU run regenerates evidence directly from the hash-checked teacher.
            with np.load(FROZEN/part/(name+'.npz'),allow_pickle=False) as f:
                ev = f['evidence']
        else:
            ev = teacher.evidence(img_path)
        sem,pan = annotations(root,name)
        reg = region(ev)
        if sem.shape!=ev.shape[1:]:
            raise RuntimeError('Mask size mismatch')
        scores = predict_scores(net,cv2.imread(str(img_path)),ev,reg) if net is not None else None
        eroded = cv2.erode((sem==1).astype(np.uint8),np.ones((21,21),np.uint8))
        fp = ((ev[1]==0) & (eroded!=0)).astype(np.uint8)
        nf, lab = cv2.connectedComponents(fp)
        totals['fp']+=nf-1
        if nf>1:
            totals['fp_on_large_parent']+=len(np.unique(lab[(fp!=0) & is_large(reg[2])[reg[1]]]))
        totals['eligible_pixels']+=int(reg[0].sum())
        for m,e in engines.items():
            pred = refine(ev,reg,m,scores)
            pixels = check_mask(ev[1],pred,reg)
            f,_ = e.evaluate_image(pred,sem,pan,e.annotations[name],name)
            if name in fog:
                fe[m].evaluate_image(pred,sem,pan,fe[m].annotations[name],name)
            counts = {k:int(f[k]) for k in ('TP','FP','FN')}
            by_scene[m][str(labels[name])].update(counts)
            rows.append(dict(image=name,video=group(name),method=m,scene=labels[name],fog=name in fog,
                             modified=pixels,**counts))
        if j==1 or j%25==0 or j==len(names):
            print(part,j,len(names),round(time.monotonic()-start,1),flush=True)
    metrics={m:score(e) for m,e in engines.items()}
    fog_metrics={m:score(e) for m,e in fe.items()}
    assert totals['fp']==metrics[REFERENCE]['FP']
    if part==VAL:
        old=json.loads((BASE/'supported_zoom_validation_261129.json').read_text())
        check_counts(old['validation']['confirmed60'],metrics[REFERENCE])
        check_counts(old['fog']['confirmed60'],fog_metrics[REFERENCE])
        with (BASE/'supported_zoom_frames_261129.csv').open() as fh:
            oldrows={r['image']:r for r in csv.DictReader(fh) if r['method']=='confirmed60'}
        if set(names)!=oldrows.keys() or not all(
                all(r[c]==int(oldrows[r['image']][c]) for c in ('TP','FP','FN'))
                for r in rows if r['method']==REFERENCE):
            raise RuntimeError('Per-frame #19580 mismatch')
    return dict(metrics=metrics,fog=fog_metrics,by_scene=by_scene,diagnostics=totals,
                frames=len(names),fog_frames=len(fog)),rows


def table(name,rows):
    path=OUT/(name+'_261222.csv')
    tmp=path.with_suffix('.partial')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp,path)


def replay():
    """No fitting, no checkpoint creation, no policy selection. Diagnostic control only."""
    from eval_native_261129 import paired_ci
    plan=split_plan()
    result={'trained':False,'source':'#19580 archived inputs; deterministic inward trim only',
            'counts':{k:len(plan[k]) for k in ['fit','cal','val']}}
    for key,part in [('cal',CAL),('val',VAL)]:
        stats,rows=evaluate(part,plan[key],[REFERENCE,RULE])
        stats['bootstrap']=paired_ci(rows,[REFERENCE,RULE])
        result[key]=stats
        print(key,stats['diagnostics'],{k:[round(a[q],5) for q in ('Q','FP','FN','WE_acc','mIoU')]
              for k,a in stats['metrics'].items()},flush=True)
        table('control_'+key,rows)
    write(OUT/'control_261222.json',result)


def evaluate_trained(teacher,plan):
    from train_maritime_261129 import china_time
    from eval_native_261129 import paired_ci
    net=load_net('cuda')
    path=OUT/'calibration_261222.json'
    calibration,rows=evaluate(CAL,plan['cal'],[REFERENCE,RULE,*POLICIES],net,teacher)
    table('calibration',rows)
    scores=calibration['metrics']
    allowed=[k for k in POLICIES if safe(scores[REFERENCE],scores[k])]
    def merit(k):
        return scores[k]['Q']+.20*scores[k]['WE_acc']+.10*scores[k]['tiny_F1']
    chosen=max(allowed,key=merit) if allowed else 'guard_strict'
    calibration.update(eligible=allowed,selected=chosen,policies=POLICIES,weights=fingerprint(WEIGHTS))
    if path.exists():
        prev=json.loads(path.read_text())
        if any(prev[k]!=calibration[k] for k in ('weights','selected','eligible')):
            raise RuntimeError('Previous calibration disagrees. Use a separate experiment.')
    write(path,calibration)
    print('Locked policy',chosen,'calibration eligible',allowed,flush=True)
    result,rows=evaluate(VAL,plan['val'],[REFERENCE,RULE,chosen],net,teacher)
    table('frames',rows)
    metrics=result['metrics']
    fog=result['fog']
    lookup={r['image']:r for r in rows if r['method']==REFERENCE}
    checks=dict(calibration=chosen in allowed,overall=safe(metrics[REFERENCE],metrics[chosen]),
                fog=fog_safe(fog[REFERENCE],fog[chosen]),
                no_lost_frame_tp=all(r['TP']>=lookup[r['image']]['TP'] for r in rows if r['method']==chosen))
    # A global gain must not hide a rise in false alarms in either major environment.
    for scene in ('river_like','sea_like'):
        checks[scene] = (result['by_scene'][chosen][scene]['FP'] <=
                         result['by_scene'][REFERENCE][scene]['FP'])
    ok=all(checks.values())
    decision=dict(reference=19580,candidate=chosen,recommended=chosen if ok else REFERENCE,
        eligible=ok,checks=checks,validation=metrics,fog=fog,by_scene=result['by_scene'],
        frames=result['frames'],fog_frames=result['fog_frames'],diagnostics=result['diagnostics'],
        weights=fingerprint(WEIGHTS),model_code=fingerprint(Path(__file__).with_name('shore_guard_261222.py')),
        paired_video_bootstrap=paired_ci(rows,[REFERENCE,chosen]),official_score=None,
        finished=china_time().isoformat())
    write(OUT/'decision_261222.json',decision)
    return decision
