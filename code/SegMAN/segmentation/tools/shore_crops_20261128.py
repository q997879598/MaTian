"""Sample from the sequence-isolated LaRS training split with aligned RGB and panoptic labels."""
import cv2
import numpy as np
import torch
from PIL import Image
from train_dynamic_detail_20261124 import TrainingCrops, ROOT, MEAN, STD

SEED=202611281
W,H=512,384


class ShoreCrops(TrainingCrops):
    def __init__(self,count):
        super().__init__(count)
        self.tiny={n:[o for o in self.objects[n] if np.hypot(*o['bbox'][2:])<=32] for n in self.positive}
        self.tiny_names=sorted(n for n,os in self.tiny.items() if os)
        self.fog_tiny=sorted(set(self.tiny_names)&self.is_fog)
        self.fog_fit=sorted(set(self.fit)&self.is_fog)

    def __getitem__(self,index):
        rng=np.random.default_rng(SEED+index)
        mode=rng.choice(['tiny','edge','water','general'],p=[.40,.30,.17,.13])
        pool=self.tiny_names if mode=='tiny' else self.fit
        if rng.random()<.28:
            fog_pool=self.fog_tiny if mode=='tiny' else self.fog_fit
            if fog_pool:pool=fog_pool
        name=pool[int(rng.integers(len(pool)))]
        root=ROOT/'train'
        path=root/'images'/(name+'.jpg')
        if name in self.fog_paths and rng.random()<.28:path=self.fog_paths[name]
        image=cv2.imread(str(path))
        sem=np.array(Image.open(root/'semantic_masks'/(name+'.png')))
        with Image.open(root/'panoptic_masks'/(name+'.png')) as f:pan=np.asarray(f.convert('RGB'))
        cat=pan[:,:,0]
        h,w=sem.shape
        if image.shape[:2]!=(h,w):image=cv2.resize(image,(w,h))
        # Crowd dynamic regions keep semantic supervision but have no instance-gate label.
        dynamic=((cat>=11)&(sem==0)).astype(np.uint8)
        crowd=[s['id'] for s in self.records[name] if s['category_id'] in self.things and s.get('iscrowd')]
        small_ids=[s['id'] for s in self.tiny.get(name,())]
        small=np.zeros_like(dynamic)
        if crowd or small_ids:
            ids=cat.astype(np.int32)+(pan[:,:,1].astype(np.int32)<<8)+(pan[:,:,2].astype(np.int32)<<16)
            if crowd:dynamic[np.isin(ids,crowd)]=255
            if small_ids:small=(np.isin(ids,small_ids)&(sem==0)).astype(np.uint8)
        water=(sem==1).astype(np.uint8)
        static=((sem==0)&(dynamic==0)).astype(np.uint8)
        k=np.ones((7,7),np.uint8)
        edge=((cv2.dilate(water,k)&cv2.dilate(static,k))!=0)&((water|static)!=0)
        scale=rng.uniform(.85,1.8) if mode=='tiny' else rng.uniform(.65,1.50)
        sw=min(w,round(W/scale));sh=min(h,round(H/scale))
        cx,cy=rng.uniform(0,w),rng.uniform(0,h)
        if mode=='tiny':
            o=self.tiny[name][int(rng.integers(len(self.tiny[name])))]
            x,y,bw,bh=o['bbox'];cx,cy=x+bw/2,y+bh/2
        elif mode in ('edge','water'):
            spatial=edge if mode=='edge' else water.astype(bool)
            points=np.flatnonzero(spatial[::3,::3])
            if len(points):
                j=int(rng.choice(points));cy,cx=np.unravel_index(j,spatial[::3,::3].shape);cy*=3;cx*=3
        x=int(np.clip(cx-rng.uniform(.25,.75)*sw,0,w-sw))
        y=int(np.clip(cy-rng.uniform(.25,.75)*sh,0,h-sh))
        sl=np.s_[y:y+sh,x:x+sw]
        color=cv2.resize(image[sl],(W,H),interpolation=cv2.INTER_AREA if sw>W else cv2.INTER_LINEAR)[:,:,::-1]
        def label(mask):return cv2.resize(mask[sl],(W,H),interpolation=cv2.INTER_NEAREST)
        target=np.stack([label(sem),label(dynamic),label(edge.astype(np.uint8)),label(small)])
        if rng.random()<.5:color=color[:,::-1];target=target[:,:,::-1]
        return torch.from_numpy(((color-MEAN)/STD).transpose(2,0,1).copy()),torch.from_numpy(target.copy())
