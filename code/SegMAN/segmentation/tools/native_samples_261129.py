"""Aspect-preserving LaRS views with true tiny-instance, shore and hard-water sampling."""
from collections import defaultdict
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from maritime_data_261129 import MaritimeCrops, ROOT, SOURCE_PROB, group, letterbox, source

H,W=560,840
SEED=29261129


class NativeSamples(MaritimeCrops):
    def __init__(self,fit,count):
        super().__init__(fit,count)
        flags=json.loads((ROOT/'train/image_annotations.json').read_text())['annotations']
        hard={Path(a['file_name']).stem for a in flags if a['labels']['reflections']=='heavy' or
              any(a['labels']['special'][k] for k in ('glitter','wakes','rain'))}
        self.small={n:[o for o in self.pos[n] if np.hypot(*o['bbox'][2:])<=32] for n in fit}
        for n in fit:
            for flag,tag in [(self.small[n],'tiny'),(n in hard,'hard'),(n in self.flags and self.small[n],'fogtiny')]:
                if flag:self.pools[source(n),tag][group(n)].append(n)

    def __getitem__(self,index):
        rng=np.random.default_rng(SEED+index)
        src=str(rng.choice(list(SOURCE_PROB),p=list(SOURCE_PROB.values())))
        mode=str(rng.choice(['scene','tiny','water','shore','objects','fogtiny'],p=[.31,.22,.16,.12,.12,.07]))
        tag={'scene':'any','water':'hard','shore':'any'}.get(mode,mode)
        pool=self.pools[src,tag] or self.pools[src,'tiny' if mode=='fogtiny' else 'any'] or self.pools[src,'any']
        names=pool[rng.choice(list(pool))]
        n=names[rng.integers(len(names))]
        path=self.root/'images'/(n+'.jpg')
        if n in self.fog and rng.random()<.20:path=self.fog[n]
        bgr=cv2.imread(str(path))
        if bgr is None:raise OSError(path)
        sem=np.array(Image.open(self.root/'semantic_masks'/(n+'.png')))
        h,w=sem.shape
        if bgr.shape[:2]!=(h,w):bgr=cv2.resize(bgr,(w,h))
        x,y,cw,ch=0,0,w,h
        if mode!='scene':
            zoom=rng.uniform(1.25,2.7) if mode in ('tiny','fogtiny') else rng.uniform(.8,1.65)
            scale=min(w/W,h/H,1/zoom)
            cw,ch=max(1,round(W*scale)),max(1,round(H*scale))
            cx,cy=rng.random()*w,rng.random()*h
            objects=self.small[n] if mode in ('tiny','fogtiny') else self.pos[n]
            if mode in ('tiny','fogtiny','objects') and objects:
                obj=objects[rng.integers(len(objects))]
                bx,by,bw,bh=obj['bbox'];cx,cy=bx+bw/2,by+bh/2
            elif mode in ('shore','water'):
                low=sem[::4,::4]
                water=(low==1).astype(np.uint8)
                points=water
                if mode=='shore':
                    k=np.ones((5,5),np.uint8)
                    points=cv2.dilate(water,k)&cv2.dilate((low==0).astype(np.uint8),k)
                coords=np.flatnonzero(points)
                if len(coords):
                    cy,cx=np.unravel_index(rng.choice(coords),points.shape);cy,cx=cy*4,cx*4
            x=int(np.clip(cx-rng.uniform(.18,.82)*cw,0,w-cw))
            y=int(np.clip(cy-rng.uniform(.18,.82)*ch,0,h-ch))
        sl=np.s_[y:y+ch,x:x+cw]
        img=letterbox(bgr[sl][:,:,::-1],H,W,cv2.INTER_AREA if cw>W else cv2.INTER_LINEAR,(124,116,104))
        label=letterbox(sem[sl],H,W,cv2.INTER_NEAREST,255)
        with Image.open(self.root/'panoptic_masks'/(n+'.png')) as f:
            rgb=np.asarray(f.crop((x,y,x+cw,y+ch)).convert('RGB'))
        rgb=letterbox(rgb,H,W,cv2.INTER_NEAREST,(0,0,0)).astype(np.int32)
        ids=rgb[:,:,0]+(rgb[:,:,1]<<8)+(rgb[:,:,2]<<16)
        weights=np.ones((H,W),np.uint8)
        for obj in self.items[n]:
            inside=(ids==obj['id'])&(label==0)
            if obj.get('iscrowd'):
                label[inside]=255
            else:
                label[inside]=3
                weights[inside]=np.clip(round(48/max(obj['area'],1)**.5),2,12)
        if rng.random()<.6:
            a=rng.uniform(.78,1.24);b=rng.uniform(-15,15)
            img=np.clip(img.astype(np.float32)*a+b,0,255).astype(np.uint8)
        if rng.random()<.5:img,label,weights=img[:,::-1],label[:,::-1],weights[:,::-1]
        return (torch.from_numpy(img.transpose(2,0,1).copy()),torch.from_numpy(label.copy()),torch.from_numpy(weights.copy()))
