"""Make a three-row native-image error comparison using predefined case-selection rules."""
import csv
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import mmcv
import numpy as np
import torch
from mmcv.utils import import_modules_from_strings
from mmseg.apis import init_segmentor,inference_segmentor
from PIL import Image

from cache_evidence_20261127 import PARENT, ROOT, CONFIG
from train_scale_refine_20261127 import evaluator,fog_names,atomic_json

OUT=Path('outputs/segman_b_resume_20261128')


def load(cfg,weights):
    config=mmcv.Config.fromfile(cfg)
    import_modules_from_strings(**config.custom_imports)
    return init_segmentor(config,str(weights)).eval()


def read_csv(path):
    with path.open(newline='') as f:return {r['image']:r for r in csv.DictReader(f)}


def read_segments(path):
    d=json.loads(path.read_text())
    rows=d['frames'] if isinstance(d,dict) else d
    return {r['image_name']:[s for s in r['segment_data'] if s['type'] in ('TP','FN')] for r in rows}


def overlay(rgb,mask):
    out=rgb.copy()
    contours,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    out[mask]=(.68*out[mask]+.32*np.array([255,137,38])).astype(np.uint8)
    cv2.drawContours(out,contours,-1,(255,168,32),1)
    return out


def main():
    torch.set_num_threads(2);cv2.setNumThreads(1)
    chosen=json.loads((OUT/'final_selection_20261128.json').read_text())
    parent_dir=PARENT.parent/'scores/all'
    target=Path(chosen['export_dir'])
    date=chosen['checkpoint'].rsplit('_',1)[1].split('.')[0]
    old,new=read_csv(parent_dir/'frames.csv'),read_csv(target/('frames_'+date+'.csv'))
    before,after=read_segments(parent_dir/'segments.json'),read_segments(target/('segments_'+date+'.json'))
    official=evaluator(ROOT/'val');fog=fog_names(ROOT/'val')
    gain=max(sorted(new),key=lambda n:int(old[n]['FP'])-int(new[n]['FP']))
    def candidates(fog_only,from_type,to_type):
        matches=[]
        for n in sorted(new):
            if (fog_only and n not in fog) or n==gain:continue
            for i,(a,b) in enumerate(zip(before[n],after[n])):
                if a['type']==from_type and b['type']==to_type:
                    matches.append((a['diagonal'],n,i))
        return sorted(matches)
    misses=candidates(False,'TP','FN') or candidates(False,'FN','FN')
    fog_recoveries=candidates(True,'FN','TP')
    fog_examples=fog_recoveries or candidates(True,'FN','FN')
    # Pick the largest bbox up to 32 px where possible so the figure is readable.
    def pick(items):
        small=[t for t in items if t[0]<=32]
        return max(small or items)
    _,miss,mi=pick(misses)
    _,mist,fi=pick(fog_examples)
    cases=[(gain,None,'Reduced false alarms'),(miss,mi,'Missed obstacle'),
           (mist,fi,'Fog: recovered obstacle' if fog_recoveries else 'Fog: persistent miss')]
    nets=(load(CONFIG,PARENT),load(chosen['config'],chosen['checkpoint']))
    fig,axes=plt.subplots(3,4,figsize=(12,7.5))
    notes=[]
    for row,(n,idx,title) in enumerate(cases):
        root=ROOT/'val';path=str(root/'images'/(n+'.jpg'))
        rgb=cv2.cvtColor(cv2.imread(path),cv2.COLOR_BGR2RGB)
        sem=np.array(Image.open(root/'semantic_masks'/(n+'.png')))
        h,w=sem.shape
        masks=[inference_segmentor(net,path)[0] for net in nets]
        if idx is None:
            k=official.cfg.EVALUATION.FP_WATER_EROSION_SIZE
            water=cv2.erode((sem==1).astype(np.uint8),np.ones((k,k),np.uint8)).astype(bool)
            old_fp=water&(masks[0]==0)
            new_fp=water&(masks[1]==0)
            _,ids,stats,centers=cv2.connectedComponentsWithStats(old_fp.astype(np.uint8))
            if len(stats)>1:
                overlap=np.bincount(ids[new_fp],minlength=len(stats))
                eligible=np.nonzero(overlap[1:]==0)[0]+1
                if not len(eligible):
                    eligible=np.arange(1,len(stats))
                j=int(eligible[np.argmax(stats[eligible,cv2.CC_STAT_AREA]-overlap[eligible])])
                x,y,bw,bh=map(int,stats[j,:4]);cx,cy=centers[j]
                extra=f'{int(stats[j,cv2.CC_STAT_AREA])} FP pixels to {int(overlap[j])}'
            else:
                cx,cy=w/2,h/2;bw,bh=30,30;x,y=cx-15,cy-15;extra=''
        else:
            anns=[s for s in official.annotations[n]['segments_info'] if s['category_id'] in official.cfg.PANOPTIC.DYN_OBST_IDS]
            x,y,bw,bh=anns[idx]['bbox'];cx,cy=x+bw/2,y+bh/2
            extra=f"coverage {before[n][idx]['coverage']:.2f} to {after[n][idx]['coverage']:.2f}"
        side=min(min(w,h),max(96,min(400,int(max(bw,bh)*3.2))))
        left=int(np.clip(cx-side/2,0,w-side));top=int(np.clip(cy-side/2,0,h-side))
        sl=np.s_[top:top+side,left:left+side]
        images=[rgb,overlay(rgb,sem==0),overlay(rgb,masks[0]==0),overlay(rgb,masks[1]==0)]
        for col,(ax,im) in enumerate(zip(axes[row],images)):
            ax.imshow(im[sl],interpolation='nearest');ax.set_xticks([]);ax.set_yticks([])
            ax.add_patch(Rectangle((x-left-1,y-top-1),bw+2,bh+2,fill=False,edgecolor='#55dce1',linestyle='--',linewidth=1.0))
            if row==0:ax.set_title(['Original RGB','Ground truth','Nov 24 model','Selected model'][col],fontsize=11)
            if col==0:ax.set_ylabel(title+'\n'+extra,fontsize=8)
        notes.append(dict(image=n,reason=title,crop_xywh=[left,top,side,side],source_instance_index=idx,change=extra))
    fig.tight_layout(pad=.7)
    fig.savefig(OUT/'error_cases_20261128.png',dpi=155,bbox_inches='tight')
    plt.close(fig)
    atomic_json(OUT/'case_index_20261128.json',notes)
    print('case figure',notes,flush=True)


if __name__=='__main__':
    main()
