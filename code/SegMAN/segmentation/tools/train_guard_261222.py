"""Manual GPU entry point. Never starts training on import or without --train."""
import argparse
import copy
import fcntl
import gc
import json
import math
import os
import shutil
import sys
import time
from datetime import timedelta

os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ['MPLBACKEND']='Agg'
import cv2
import numpy as np
import torch
from PIL import Image

from shore_guard_261222 import (HERE, ROOT, OUT, WEIGHTS, SEED, SIDE, CROPS,
                               ShoreGuard, crops, loss_for)
sys.path.insert(0,str(HERE))
from eval_guard_261222 import split_plan, write, check_teacher, evaluate_trained
from archive_native_261129 import fingerprint

EPOCHS=12
BATCH=32
RESUME=OUT/'resume_261222.pth'
BANK=OUT/'bank_261222'


def stat(stage,**fields):
    from train_maritime_261129 import china_time
    record=dict(stage=stage,updated=china_time().isoformat(timespec='seconds'),**fields)
    write(OUT/'progress_261222.json',record)
    print(json.dumps(record,ensure_ascii=False),flush=True)


def filename(n):
    return BANK/(n+'_261222.npy')


def load_one(n):
    a=np.load(filename(n),allow_pickle=False)
    if a.dtype!=np.uint8 or a.shape!=(CROPS,16,SIDE,SIDE):
        raise RuntimeError('Patch bank mismatch: '+n)
    return a


def collect(plan,teacher):
    from train_maritime_261129 import china_time
    BANK.mkdir(exist_ok=True)
    names=plan['fit']
    todo=[n for n in names if not filename(n).exists()]
    need=len(todo)*(CROPS*16*SIDE*SIDE+512)+1024**3
    if shutil.disk_usage(BANK).free<need:
        raise RuntimeError('Need %.2f GiB free for checkpointed crops'%(need/1024**3))
    root=ROOT/'train'
    start=time.monotonic()
    total=len(todo)
    count=0
    for i,n in enumerate(names):
        dest=filename(n)
        if dest.exists():
            continue
        bgr=cv2.imread(str(root/'images'/(n+'.jpg')))
        if bgr is None:
            raise FileNotFoundError(n)
        with Image.open(root/'semantic_masks'/(n+'.png')) as f:
            sem=np.array(f)
        with Image.open(root/'panoptic_masks'/(n+'.png')) as f:
            pan=np.array(f.convert('RGB'))
        with torch.inference_mode():
            ev=teacher.evidence(bgr)
        batch=crops(bgr,ev,sem,pan,SEED+i)
        temp=dest.with_suffix('.partial')
        with temp.open('wb') as f:
            np.save(f,batch,allow_pickle=False)
        os.replace(temp,dest)
        count+=1
        if count in (1,total) or count%25==0:
            seconds=(time.monotonic()-start)/count
            stat('collect',ready=len(names)-total+count,total=len(names),seconds_per_image=seconds,
                 collect_eta=(china_time()+timedelta(seconds=(total-count)*seconds)).isoformat(timespec='seconds'))
    stat('bank_ready',images=len(names),crops=len(names)*CROPS)


def batches(names,epoch):
    rng=np.random.default_rng(SEED+epoch)
    order=rng.permutation(len(names))
    for j in range(0,len(order),32):
        chunk=np.concatenate([load_one(names[i]) for i in order[j:j+32]])
        ids=rng.permutation(len(chunk))
        for offset in range(0,len(ids),BATCH):
            data=chunk[ids[offset:offset+BATCH]]
            data[::2]=data[::2,:,:,::-1].copy()
            yield torch.from_numpy(data)


@torch.no_grad()
def update_ema(ema,model,step):
    rate=max(.01,8/(step+9))
    buffers=ema.state_dict()
    for key,new in model.state_dict().items():
        val=buffers[key]
        if val.is_floating_point():
            val.lerp_(new,rate)
        else:
            val.copy_(new)


def train(plan,identity):
    from train_maritime_261129 import china_time,save
    torch.manual_seed(SEED)
    model=ShoreGuard().cuda().train()
    ema=copy.deepcopy(model).eval().requires_grad_(False)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0002)
    steps_per_epoch=math.ceil(len(plan['fit'])*CROPS/BATCH)
    total=steps_per_epoch*EPOCHS
    start_epoch=step=0
    if RESUME.exists():
        state=torch.load(RESUME,map_location='cpu',weights_only=True)
        if state['identity']!=identity:
            raise RuntimeError('Resume mismatch')
        model.load_state_dict(state['net'])
        ema.load_state_dict(state['ema'])
        opt.load_state_dict(state['opt'])
        start_epoch,step=state['epoch'],state['step']
        if step!=steps_per_epoch*start_epoch:
            raise RuntimeError('Resume counter mismatch')
    t=time.monotonic()
    initial=step
    for epoch in range(start_epoch,EPOCHS):
        losses=[]
        for batch in batches(plan['fit'],epoch):
            x=batch.cuda(non_blocking=True)
            scale=min(1.,(step+1)/180)*(.08+.92*math.cos(.5*math.pi*step/total)**2)
            for g in opt.param_groups:
                g['lr']=.001*scale
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=torch.cuda.is_bf16_supported()):
                logits=model(x[:,:11])
            loss=loss_for(logits,x)
            if not torch.isfinite(loss):
                raise FloatingPointError(step)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
            opt.step()
            step+=1
            update_ema(ema,model,step)
            losses.append(loss.item())
            if step%100==0 or step==total or step==1:
                rate=(time.monotonic()-t)/(step-initial)
                stat('fit',epoch=epoch+1,step=step,steps=total,mean_loss=float(np.mean(losses[-100:])),
                     fit_eta=(china_time()+timedelta(seconds=rate*(total-step))).isoformat(timespec='seconds'))
        if step!=(epoch+1)*steps_per_epoch:
            raise RuntimeError('Incomplete training epoch')
        save(RESUME,dict(identity=identity,epoch=epoch+1,step=step,net=model.state_dict(),
                         ema=ema.state_dict(),opt=opt.state_dict()))
    save(WEIGHTS,ema.state_dict())
    write(OUT/'train_done_261222.json',dict(step=step,epochs=EPOCHS,weights=fingerprint(WEIGHTS),
          identity=identity,finished=china_time().isoformat(),images=len(plan['fit']),crops=len(plan['fit'])*CROPS))


def describe(result):
    a,b=[result['validation'][k] for k in ('reference',result['candidate'])]
    return (f'复核完成，198 张验证图 FP {a["FP"]} → {b["FP"]}，FN {a["FN"]} → {b["FN"]}，'
            f'Q {a["Q"]:.3f} → {b["Q"]:.3f}，推荐 {result["recommended"]}。没有提交隐藏测试。')


def pipeline():
    from archive_guard_261222 import snapshot
    from cache_review_261212 import ReviewEvidence
    decision=OUT/'decision_261222.json'
    if decision.exists():
        result=json.loads(decision.read_text())
        print('Completed. No training or policy change.')
        snapshot('evaluated', describe(result))
        return
    plan=split_plan()
    plan.update(seed=SEED,batch=BATCH,epochs=EPOCHS,crops=CROPS,side=SIDE,
                teacher=check_teacher(),code={n:fingerprint(HERE/'tools'/n) for n in
                ('shore_guard_261222.py','eval_guard_261222.py','train_guard_261222.py',
                 'cache_review_261212.py','native_inference_261129.py','predict_maritime_261129.py')})
    lock=OUT/'plan_261222.json'
    if lock.exists() and json.loads(lock.read_text())!=plan:
        raise RuntimeError('Plan changed, do not reuse an older bank or checkpoint')
    if not lock.exists() and (BANK.exists() or RESUME.exists() or WEIGHTS.exists()):
        raise RuntimeError('Missing plan for existing model or bank')
    write(lock,plan)
    identity=fingerprint(lock)
    done=OUT/'train_done_261222.json'
    if not done.exists():
        if not (BANK.exists() and all(filename(n).is_file() for n in plan['fit'])):
            teacher=ReviewEvidence()
            collect(plan,teacher)
            del teacher
            gc.collect()
            torch.cuda.empty_cache()
        train(plan,identity)
        snapshot('trained','岸线复核头已完成训练，尚待校准与验证。')
    if json.loads(done.read_text())['identity']!=identity:
        raise RuntimeError('Incompatible checkpoint')
    stat('calibration_and_validation')
    result=evaluate_trained(ReviewEvidence(),plan)
    msg=describe(result)
    stat('finished',message=msg)
    snapshot('evaluated',msg)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--train',action='store_true',help='Explicit GPU training, then calibration and validation')
    if not ap.parse_args().train:
        ap.print_help()
        return
    if not torch.cuda.is_available():
        raise SystemExit('No CUDA device. Training has not started.')
    os.chdir(HERE)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'run_261222.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        pipeline()


if __name__=='__main__':
    main()
