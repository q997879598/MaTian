"""Train the native mask head and select EMA checkpoints using held-out training videos only."""
import argparse
from collections import defaultdict
import copy
import json
import math
import time
from datetime import timedelta

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader,Subset

from eval_dynamic_detail_20261124 import evaluator
from maritime_data_261129 import ROOT,group,make_split,source,stable
from native_expert_261129 import BEST,RUN,NativeExpert
from native_inference_261129 import native_views,merge4
from native_samples_261129 import NativeSamples,SEED
from train_maritime_261129 import china_time,normalize,save,write_json
from train_scale_refine_20261127 import annotations,summary


def losses(pred,truth,weights):
    coarse,fine,edge_logits=pred
    valid=(truth!=255)
    boundary=torch.zeros_like(valid)
    dh=(truth[:,1:]!=truth[:,:-1]) & valid[:,1:] & valid[:,:-1]
    dw=(truth[:,:,1:]!=truth[:,:,:-1]) & valid[:,:,1:] & valid[:,:,:-1]
    boundary[:,1:]|=dh;boundary[:,:-1]|=dh
    boundary[:,:,1:]|=dw;boundary[:,:,:-1]|=dw
    band=F.max_pool2d(boundary[:,None].float(),5,1,2)[:,0]
    y=truth.long()
    inst=weights.float()*valid
    def semantic(logits):
        ce=F.cross_entropy(logits,y,ignore_index=255,reduction='none')
        dyn=logits.softmax(1)[:,3];pos=(y==3)
        tp=(dyn*pos).sum();fp=(dyn*valid*(~pos)).sum();fn=((1-dyn)*pos).sum()
        tversky=1-(tp+1)/(tp+.42*fp+.58*fn+1)
        return (ce*inst).sum()/inst.sum().clamp_min(1)+.25*tversky,ce
    low,_=semantic(coarse)
    high,ce=semantic(fine)
    # Supervise uncertain coarse pixels and true contours, including small missed masks.
    with torch.no_grad():
        best=coarse.softmax(1).topk(2,dim=1).values
        uncertain=(best[:,0]-best[:,1]<.50)
        points=(band.bool()|uncertain|(weights>=5))&valid
        water=(y==1)
        water_error=(fine.softmax(1)[:,0]+fine.softmax(1)[:,3]>.22)&water
    point=(ce*points).sum()/points.sum().clamp_min(1)
    hard=(ce*water_error).sum()/water_error.sum().clamp_min(32)
    edge=F.binary_cross_entropy_with_logits(edge_logits[:,0],boundary.float(),reduction='none')
    edge_w=(1+5*boundary.float())*valid
    return low+high+.20*point+.07*hard+.08*(edge*edge_w).sum()/edge_w.sum().clamp_min(1)


def size_counts(engine):
    counts=np.zeros((5,3),dtype=int)
    for r in engine.maritime_metrics._frame_data:
        for o in r['segment_data']:
            b=np.searchsorted([16,32,64,128],o['diagonal'],side='left')
            counts[b,('TP','FP','FN').index(o['type'])]+=1
    return counts


def score(engine):
    result=summary(engine)
    counts=size_counts(engine)
    t,p,n=counts[0]
    result['tiny_F1']=float(200*t/max(1,2*t+p+n))
    result['tiny_Re']=float(100*t/max(1,t+n))
    result['size_TP_FP_FN']=counts.tolist()
    result['selection']=.65*result['Q']+.20*result['tiny_F1']+.15*result['WE_acc']
    return result


@torch.inference_mode()
def probe(net,names):
    root=ROOT/'train'
    engine=evaluator(root)
    for n in names:
        bgr=cv2.imread(str(root/'images'/(n+'.jpg')))
        pred=merge4(native_views(net,bgr[:,:,::-1])[1]).argmax(0).byte().cpu().numpy()
        sem,pan=annotations(root,n)
        engine.evaluate_image(pred,sem,pan,engine.annotations[n],n)
    return score(engine)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--steps',type=int,default=32000)
    ap.add_argument('--batch',type=int,default=3)
    ap.add_argument('--probe-every',type=int,default=3200)
    args=ap.parse_args()
    torch.manual_seed(SEED);torch.set_num_threads(2);cv2.setNumThreads(0)
    split=make_split()
    all_names=(ROOT/'train/image_list.txt').read_text().splitlines()
    held=set(all_names)-set(split['fit'])
    by_source=defaultdict(lambda:defaultdict(list))
    for n in sorted(held):by_source[source(n)][group(n)].append(n)
    probe_names=[];fusion_names=[]
    for src,videos in sorted(by_source.items()):
        ids=sorted(videos,key=stable)
        # Keep a source with just one held video intact for independent fusion calibration.
        cut=min(len(ids)-1,max(1,round(len(ids)/3)))
        for subset,limit,dest in ((ids[:cut],8,probe_names),(ids[cut:],24,fusion_names)):
            clips=[sorted(videos[vid],key=stable) for vid in subset]
            pool=[clip[i] for i in range(max(map(len,clips),default=0)) for clip in clips if i<len(clip)]
            dest.extend(pool[:limit])
    assert not set(map(group,probe_names)) & set(map(group,fusion_names))
    assert not set(split['fit']) & set(probe_names+fusion_names)
    write_json(RUN/'split_native_261129.json',{**split,'probe':sorted(probe_names),'fusion':sorted(fusion_names),
                                               'seed':SEED,'args':vars(args)})
    net=NativeExpert().initialize().cuda().eval()
    net.head.train()
    ema=copy.deepcopy(net.head).requires_grad_(False).eval()
    opt=torch.optim.AdamW(net.head.parameters(),lr=2.5e-4,weight_decay=.035)
    resume=RUN/'resume_native_261129.pth';history=[];at=0;best=-1.
    if resume.is_file():
        saved=torch.load(resume,map_location='cpu')
        if saved['args']!=vars(args):raise ValueError('Resume schedule mismatch')
        net.head.load_state_dict(saved['head']);ema.load_state_dict(saved['ema']);opt.load_state_dict(saved['opt'])
        history=saved['history'];at=saved['step'];best=saved['best'];del saved
    data=NativeSamples(split['fit'],args.steps*args.batch)
    loader=DataLoader(Subset(data,range(at*args.batch,len(data))),batch_size=args.batch,num_workers=4,
                      pin_memory=True,prefetch_factor=1)
    start=time.monotonic();running=[];probe_time=0.
    print('fit',len(split['fit']),'probe',len(probe_names),'learned',sum(p.numel() for p in net.head.parameters()),'start',at,flush=True)
    for step,(img,target,weights) in enumerate(loader,at+1):
        frac=(step-1)/args.steps
        opt.param_groups[0]['lr']=2.5e-4*min(1,step/600)*(.05+.95*(1+math.cos(math.pi*frac))/2)
        img,target,weights=(v.cuda(non_blocking=True) for v in (img,target,weights))
        with torch.autocast('cuda',dtype=torch.bfloat16):
            pred=net(normalize(img))
        loss=losses(pred,target,weights)
        if not torch.isfinite(loss):raise FloatingPointError(step)
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(net.head.parameters(),3.);opt.step()
        with torch.no_grad():
            decay=min(.997,(step+1)/(step+10))
            torch._foreach_lerp_(list(ema.parameters()),list(net.head.parameters()),1-decay)
        running.append(float(loss.detach()))
        do_probe=step%args.probe_every==0 or step==args.steps
        if do_probe:
            tic=time.monotonic()
            live=net.head;net.head=ema
            try:r=probe(net,probe_names)
            finally:net.head=live
            history.append(dict(step=step,**r))
            if r['selection']>best:
                best=r['selection'];save(BEST,ema.state_dict())
            write_json(RUN/'probes_261129.json',history)
            probe_time+=time.monotonic()-tic
            print('probe',step,r['Q'],r['tiny_F1'],r['WE_acc'],flush=True)
        if step%250==0 or do_probe or step==25:
            save(resume,dict(step=step,args=vars(args),head=net.head.state_dict(),ema=ema.state_dict(),
                             opt=opt.state_dict(),history=history,best=best))
        if step in (1,10,25) or step%100==0:
            sec=(time.monotonic()-start-probe_time)/(step-at)
            estimated=(args.steps-step)*sec+max(0,(args.steps-step)//args.probe_every)*max(22,probe_time/max(len(history),1))
            status=dict(step=step,steps=args.steps,batch=args.batch,mean_loss=sum(running)/len(running),
                        seconds_per_step=sec,train_eta=(china_time()+timedelta(seconds=estimated)).isoformat(timespec='seconds'),
                        updated=china_time().isoformat(timespec='seconds'),probes=len(history))
            write_json(RUN/'progress_native_261129.json',status)
            print(json.dumps(status),flush=True);running.clear()
    if not BEST.is_file():raise FileNotFoundError(BEST)
    write_json(RUN/'training_done_261129.json',dict(steps=args.steps,selected=max(history,key=lambda r:r['selection'])['step'],
                                                    best_selection=best,completed=china_time().isoformat()))


if __name__=='__main__':
    main()
