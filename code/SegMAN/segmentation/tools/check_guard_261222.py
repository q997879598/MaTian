"""CPU-only invariant tests. No optimizer, parameter updates or validation-time selection."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['MPLBACKEND']='Agg'
import argparse
import json
from pathlib import Path
import sys
import tempfile
import cv2
import numpy as np
import torch

from shore_guard_261222 import (HERE,BASE,ROOT,OUT,SEED,SIDE,CROPS,ShoreGuard,
    region,refine,apply_cut,features,crops,loss_for,predict_scores,REFERENCE,RULE,POLICIES)
sys.path.insert(0,str(HERE))
from eval_guard_261222 import (check_mask,split_plan,check_teacher,write,safe,
                                 fog_safe,replay,FROZEN)


def synthetic():
    # Large shoreline, tiny standalone boat, deliberate high-dynamic response and zoom addition.
    ref=np.ones((259,521),np.uint8)
    ref[:108,:]=0
    ref[:14,:]=2
    ref[152:155,200:206]=0
    ev=np.zeros((11,*ref.shape),np.uint8)
    ev[:4]=ref
    ev[0,105:108,311:325]=1
    ev[4]=132
    ev[6]=127
    ev[7]=125
    ev[8]=80
    ev[9]=125
    ev[9,:,200:244]=180
    ev[10]=123
    ev[5,100:110,50:70]=230
    return ev


def mechanics():
    ev=synthetic()
    ref=ev[1]
    reg=region(ev)
    scores=np.zeros((3,*ref.shape),np.float32)
    scores[[0,2],:,203:239]=1.
    for a,b in [(50,70),(311,325),(395,410)]:
        scores[[0,2],:,a:b]=1.
    scores[1,:,395:410]=1.
    for policy in POLICIES:
        result=refine(ev,reg,policy,scores)
        assert check_mask(ref,result,reg)>0
        assert (result[152:155,200:206]==0).all()
        assert (result[105:108,50:70]==0).all()
        assert (result[105:108,311:325]==0).all()
        assert (result[105:108,395:410]==0).all()
        assert result[107,220]==1 and result[101,220]==0
    # A 1px neck is a dangerous correction: deleting it would split an object.
    bridge=np.ones((160,240),np.uint8)
    bridge[20:110,5:104]=0
    bridge[20:110,113:213]=0
    bridge[67,104:113]=0
    e=ev[:,:160,:240].copy()
    e[:4]=bridge
    area=region(e)
    cut=np.zeros_like(bridge,bool)
    cut[67,107]=True
    assert area[0][67,107]
    assert np.array_equal(bridge,apply_cut(bridge,cut,area,1))
    # A detached low-confidence pixel inside the shore is never removed.
    assert np.array_equal(ref,apply_cut(ref,reg[0] & (np.indices(ref.shape)[0]==105),reg,3))
    for value in (0,1,2):
        v=np.full((11,17,29),value,dtype=np.uint8)
        assert np.array_equal(refine(v,region(v),RULE),v[1])
    assert np.array_equal(ref,refine(ev,reg,REFERENCE))
    assert check_mask(ref,refine(ev,reg,RULE),reg)>0
    return ev


@torch.inference_mode()
def smoke():
    import train_guard_261222 as fit
    from train_scale_refine_20261127 import annotations
    torch.manual_seed(SEED)
    ev=mechanics()
    model=ShoreGuard().eval()
    img=np.full((*ev.shape[1:],3),103,np.uint8)
    reg=region(ev)
    out=predict_scores(model,img,ev,reg)
    x=np.pad(features(img,ev),((0,0),(0,1),(0,1)),mode='edge')
    full=model(torch.from_numpy(x)[None])[0].sigmoid().numpy()[:,:-1,:-1]
    error=float(np.max(np.abs(out[:,reg[0]]-full[:,reg[0]])))
    assert error<1e-5, error
    old=json.loads((HERE/'outputs/segman_review_261212/decision_261212.json').read_text())
    for key,fn in [('validation',safe),('fog',fog_safe)]:
        assert not fn(old[key]['reference'],old[key][old['candidate']])
    assert fit.describe(old)
    split=split_plan()
    signatures=check_teacher()
    with tempfile.TemporaryDirectory() as tmp:
        bank=fit.BANK
        try:
            fit.BANK=Path(tmp)
            samples=sorted(split['cal'])[:5]
            for i,n in enumerate(samples):
                with np.load(FROZEN/'train'/(n+'.npz'),allow_pickle=False) as z:
                    ev=z['evidence']
                sem,pan=annotations(ROOT/'train',n)
                img=cv2.imread(str(ROOT/'train/images'/(n+'.jpg')))
                data=crops(img,ev,sem,pan,SEED+i)
                assert data.shape==(CROPS,16,SIDE,SIDE)
                assert data[:,11:].max()<=1
                np.save(fit.filename(n),data,allow_pickle=False)
            seen=0
            for batch in fit.batches(samples,1):
                logits=model(batch[:,:11])
                assert torch.isfinite(loss_for(logits,batch))
                seen+=len(batch)
            assert seen==len(samples)*CROPS
        finally:
            fit.BANK=bank
    assert not torch.cuda.is_available()
    result=dict(teacher='19580 confirmed60',weight_hashes=len(signatures),
                training_started=False,parameters=sum(t.numel() for t in model.parameters()),
                reference_preserved=True,tile_error=error,forward_only_samples=seen,
                tests=['synthetic neck rollback','standalone obstacle','zoom halo','instance halo',
                       'risk veto','no interior holes','all-water/sky/land','per-pixel labels',
                       'control geometry','tiled vs full','previous failed decision rejected',
                       'source groups','teacher hashes','real crop input','finite loss without fit'],
                split={k:len(split[k]) for k in ('fit','cal','val')},
                excluded_by_group=[split['excluded_fit'],split['excluded_calibration']])
    print(json.dumps(result,ensure_ascii=False),flush=True)
    return result


def main():
    os.chdir(HERE)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay',action='store_true',help='Also compare the fixed control on cached masks')
    args=parser.parse_args()
    write(OUT/'checks_261222.json',smoke())
    if args.replay:
        replay()


if __name__=='__main__':
    main()
