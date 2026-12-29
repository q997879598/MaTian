"""Freeze the five reference checkpoints. Train only the water/obstacle review head."""
import copy
import fcntl
import json
import math
import os
from pathlib import Path
import time
from datetime import timedelta

import cv2
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from archive_native_261129 import fingerprint
from archive_review_261212 import snapshot
from cache_review_261212 import RUN, ROOT, DEST, CACHE, ReviewEvidence, frames
from maritime_data_261129 import group
from review_head_261212 import ReviewHead, BEST, inputs
from train_maritime_261129 import china_time, save, write_json

SEED = 261212
SIDE = 96
CROPS = 12
BATCH = 16
EXTRA = 5200
RESUME = DEST/'resume_review_261212.pth'
BANK = CACHE/'patches_261212'


def patches(name, net, index):
    root = ROOT/'train'
    bgr = cv2.imread(str(root/'images'/(name+'.jpg')))
    sem = np.asarray(Image.open(root/'semantic_masks'/(name+'.png')))
    ev = net.evidence(bgr)
    x = inputs(bgr, ev)
    if sem.shape != ev.shape[1:]:
        raise ValueError(name)
    water = (sem == 1).astype(np.uint8)
    obstacle = (sem == 0).astype(np.uint8)
    k = np.ones((7,7), np.uint8)
    edge = cv2.dilate(water, k) & cv2.dilate(obstacle, k)
    wrong_water = (ev[1] == 0) & (water != 0)
    missed = (ev[1] == 1) & (obstacle != 0)
    # Train with original labels; avoid teaching the head that sky/void is water.
    target = np.stack((sem, edge, ev[1]))
    full = np.concatenate((x, target))
    rng = np.random.default_rng(SEED+index)
    crops = []
    height, width = sem.shape
    with Image.open(root/'panoptic_masks'/(name+'.png')) as f:
        pan = np.asarray(f.convert('RGB'))
    # LaRS stores the category in the first channel and an instance index in the rest.
    instance = (pan[:,:,0] >= 11) & (obstacle != 0)
    tiny = np.zeros_like(water)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(instance.astype(np.uint8))
    keep = np.hypot(stats[:,2], stats[:,3]) <= 40
    keep[0] = False
    tiny[keep[labels]] = 1
    boundary = np.flatnonzero(edge)
    for area, copies in [(wrong_water,3), (missed,2), (tiny,2), (edge,4), (water,1)]:
        locations = np.flatnonzero(area)
        if not len(locations):
            locations = boundary
        for _ in range(copies):
            pos = rng.choice(locations) if len(locations) else rng.integers(sem.size)
            cy, cx = divmod(pos, width)
            y = int(np.clip(cy-rng.integers(27,69), 0,height-SIDE))
            x0 = int(np.clip(cx-rng.integers(27,69), 0,width-SIDE))
            crops.append(full[:,y:y+SIDE,x0:x0+SIDE])
    return np.stack(crops)


def batch_from_bank(bank, size, step):
    rng = np.random.default_rng(SEED+step)
    ids = rng.integers(0,size*CROPS,BATCH)
    a = bank[ids // CROPS,ids % CROPS]
    a[::2] = a[::2,:,:,::-1].copy()
    return torch.from_numpy(a).cuda()


def loss_for(logits, batch):
    sem, edge, ref = batch[:,10:].unbind(1)
    valid = sem <= 1
    truth = (sem == 0).float()
    # Hard water and missed obstacles both receive extra supervision.
    weights = (1 + 2*edge.float() + 2.5*((ref == 0) & (sem == 1)).float()
               + 3*((ref == 1) & (sem == 0)).float()) * valid
    ce = F.binary_cross_entropy_with_logits(logits[:,0], truth, reduction='none')
    aux = F.binary_cross_entropy_with_logits(logits[:,1], edge.float(), reduction='none')
    return ((ce + .15*aux)*weights).sum()/weights.sum().clamp_min(1)


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    DEST.mkdir(exist_ok=True, parents=True)
    BANK.mkdir(exist_ok=True, parents=True)
    split = json.loads((RUN/'split_native_261129.json').read_text())
    names = list(split['fit'])
    rng = np.random.default_rng(SEED)
    rng.shuffle(names)
    assert not set(map(group,names)) & set(map(group,split['probe'] + frames()['train']))
    assert not set(names) & set(frames()['val'])
    manifest = json.loads((RUN/'supported_zoom_blind_manifest_261129.json').read_text())
    for f,h in manifest['model']['baseline']['weights'].items():
        if fingerprint(Path(f)) != h:
            raise ValueError(f)
    plan = dict(count=len(names),seed=SEED,fit=names,calibration=frames()['train'],
                validation=frames()['val'],steps=len(names)*2+EXTRA,
                sampling='12 original-resolution patches per image: water errors, misses, tiny objects, shoreline, water',
                original=manifest['model']['baseline']['weights'])
    write_json(DEST/'plan_261212.json',plan)
    if (DEST/'train_done_261212.json').exists():
        print('training complete, skip')
        return
    net = ReviewEvidence()
    head = ReviewHead().cuda().train()
    ema = copy.deepcopy(head).eval().requires_grad_(False)
    opt = torch.optim.AdamW(head.parameters(), lr=.001, weight_decay=.01)
    step = processed = 0
    if RESUME.exists():
        state = torch.load(RESUME,map_location='cpu')
        if state['plan'] != plan:
            raise ValueError('resume split changed')
        head.load_state_dict(state['head'])
        ema.load_state_dict(state['ema'])
        opt.load_state_dict(state['opt'])
        processed, step = state['processed'], state['step']
    bank = np.empty((len(names), CROPS, 13, SIDE, SIDE), np.uint8)
    print('fit',len(names),'parameters',sum(p.numel() for p in head.parameters()),'resume',processed,step,flush=True)
    def checkpoint():
        save(RESUME,dict(plan=plan,head=head.state_dict(),ema=ema.state_dict(),opt=opt.state_dict(),
                         processed=processed,step=step))
    def update():
        nonlocal step
        x = batch_from_bank(bank, processed, step)
        frac = step/plan['steps']
        opt.param_groups[0]['lr'] = .001*min(1,(step+1)/320)*(.05+.95*(1+math.cos(math.pi*frac))/2)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            out = head(x[:,:10])
        loss = loss_for(out,x)
        if not torch.isfinite(loss):
            raise FloatingPointError(step)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(),3.)
        opt.step()
        step += 1
        with torch.no_grad():
            rate = max(.006,9/(step+10))
            for old, new in zip(ema.state_dict().values(),head.state_dict().values()):
                if old.is_floating_point():
                    old.lerp_(new,rate)
                else:
                    old.copy_(new)
        return loss.item()

    losses = []
    times = []
    for i, name in enumerate(names):
        start = time.monotonic()
        dest = BANK/(name+'.npy')
        if not dest.exists():
            arr = patches(name, net, i)
            with dest.with_suffix('.partial').open('wb') as f:
                np.save(f,arr)
            os.replace(dest.with_suffix('.partial'), dest)
        bank[i] = np.load(dest)
        if i < processed:
            continue
        processed = i+1
        if processed >= 20:
            while step < 2*processed:
                losses.append(update())
        times.append(time.monotonic()-start)
        if processed%50==0 or processed in (20,len(names)):
            checkpoint()
        if processed in (1,10,20) or processed%25==0 or processed==len(names):
            per_frame = float(np.mean(times[-80:]))
            eta = china_time()+timedelta(seconds=(len(names)-processed)*per_frame+EXTRA*.014)
            info=dict(images=processed,total=len(names),step=step,steps=plan['steps'],
                      mean_loss=float(np.mean(losses)) if losses else None,seconds_per_image=per_frame,
                      train_eta=eta.isoformat(timespec='seconds'),updated=china_time().isoformat(timespec='seconds'))
            print(json.dumps(info),flush=True)
            write_json(DEST/'progress_261212.json',info)
            losses.clear()
    del net
    torch.cuda.empty_cache()
    while step < plan['steps']:
        losses.append(update())
        if step%500==0:
            checkpoint()
            print('replay',step,round(float(np.mean(losses)),5),flush=True)
            losses.clear()
    save(BEST,ema.state_dict())
    checkpoint()
    write_json(DEST/'train_done_261212.json',dict(step=step,finished=china_time().isoformat(),
              weights=fingerprint(BEST),images=len(names),crops=len(names)*CROPS))
    snapshot('单图水面与障碍复核头训练完成，保留 #19580 权重，开始训练内校准和固定验证')
    print('trained',step,flush=True)


if __name__ == '__main__':
    with (DEST/'fit_261212.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
