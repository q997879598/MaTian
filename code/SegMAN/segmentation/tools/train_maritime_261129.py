"""Train a compact DINOv2 adapter alongside the frozen SegMAN-B submission."""
import argparse
import json
import math
import os
import time
from datetime import datetime, timedelta, timezone

import cv2
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from dino_maritime_261129 import EXPERT, RUN, MaritimeExpert
from maritime_data_261129 import SEED, MaritimeCrops, make_split


def china_time():
    return datetime.now(timezone(timedelta(hours=8)))


def write_json(path, data):
    tmp = path.with_suffix('.partial')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False))
    os.replace(tmp, path)


def save(path, data):
    tmp = path.with_suffix('.partial')
    torch.save(data, tmp)
    os.replace(tmp, path)


def normalize(img):
    return (img.float() / 255 - img.new_tensor([.485, .456, .406], dtype=torch.float)[None,:,None,None]) / img.new_tensor([.229, .224, .225], dtype=torch.float)[None,:,None,None]


def loss_for(logits, target, weights):
    valid = target.ne(255)
    weights = valid * weights.float()
    ce = F.cross_entropy(logits, target.long(), ignore_index=255, reduction='none')
    loss = (weights * ce).sum() / weights.sum().clamp_min(1)
    dyn = logits.softmax(1)[:, 3]
    positive = (target == 3).float()
    # Per-batch soft Dice complements ordinary water/sky/static pixel supervision.
    overlap = (dyn * positive).sum()
    dice = 1 - (2*overlap+1) / ((dyn*valid).sum()+positive.sum()+1)
    return loss + .25*dice


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--steps', type=int, default=3200)
    ap.add_argument('--batch', type=int, default=4)
    args = ap.parse_args()
    cv2.setNumThreads(0)
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    RUN.mkdir(parents=True, exist_ok=True)
    split = make_split()
    write_json(RUN/'split_261129.json', split)
    model = MaritimeExpert()
    model.initialize()
    model.cuda().train()
    head = [p for n,p in model.named_parameters() if not n.startswith('backbone.')]
    tail = list(model.backbone.blocks[-2:].parameters())
    opt = torch.optim.AdamW([{'params': head}, {'params': tail}], weight_decay=.025)
    resume = RUN/'resume_261129.pth'
    at = 0
    if resume.exists():
        state = torch.load(resume, map_location='cpu')
        if (state['steps'],state['batch']) != (args.steps,args.batch):
            raise ValueError('Resume settings differ')
        model.load_state_dict(state['tuned'], strict=False)
        opt.load_state_dict(state['opt'])
        at = state['step']
        del state
    data = MaritimeCrops(split['fit'], args.steps*args.batch)
    loader = DataLoader(Subset(data, range(at*args.batch,len(data))), batch_size=args.batch,
                        num_workers=4, pin_memory=True, prefetch_factor=2)
    start = time.monotonic()
    print('training',len(split['fit']),'calibration',len(split['calibration']),
          'tunable',sum(p.numel() for p in head+tail),'start',at,flush=True)
    stats = []
    for step, (img, lab, wt) in enumerate(loader, at+1):
        frac = (step-1)/args.steps
        rate = (.1+.9*(1+math.cos(frac*math.pi))/2)*min(1,step/150)
        opt.param_groups[0]['lr'] = 3e-4*rate
        opt.param_groups[1]['lr'] = 7e-6*rate*min(1,max(0,(step-100)/150))
        img, lab, wt = (t.cuda(non_blocking=True) for t in (img,lab,wt))
        with torch.autocast('cuda',dtype=torch.bfloat16):
            logits = model(normalize(img))
        loss = loss_for(logits,lab,wt)
        if not torch.isfinite(loss):
            raise FloatingPointError(f'Non-finite loss at step {step}')
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head+tail, 2.)
        opt.step()
        stats.append(loss.item())
        if step in (1,5,20) or step%50 == 0:
            seconds = (time.monotonic()-start)/(step-at)
            info = dict(step=step,steps=args.steps,batch=args.batch,mean_loss=sum(stats)/len(stats),
                        seconds_per_step=seconds,train_eta=(china_time()+timedelta(seconds=(args.steps-step)*seconds)).isoformat(timespec='seconds'),
                        updated=china_time().isoformat(timespec='seconds'))
            write_json(RUN/'progress_261129.json',info)
            print(json.dumps(info),flush=True)
            stats.clear()
        if step%250 == 0 or step == args.steps:
            tuned = model.tuned_state()
            save(resume, dict(step=step,steps=args.steps,batch=args.batch,tuned=tuned,opt=opt.state_dict()))
            if step == args.steps:
                save(EXPERT,tuned)
    if not EXPERT.exists() and at == args.steps:
        save(EXPERT,model.tuned_state())


if __name__ == '__main__':
    main()
