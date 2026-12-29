import hashlib
import json
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import cv2
import mmcv
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from mmcv.parallel import collate,scatter
from mmcv.utils import import_modules_from_strings
from mmseg.datasets.pipelines import Compose
from mmseg.apis import init_segmentor
from mmseg.apis.inference import LoadImage
from mmseg.models.segmentors.region_fusion_20261120 import component_features
from mmseg.models.segmentors.obstacle_fusion_20261120 import ObstacleFusion20261120
from fit_obstacle_fusion_20261120 import DATA, OUT as STAGE1, SEED

OUT=Path('outputs/segman_b_region_fusion_20261120')
CFG='local_configs/segman/base/segman_b_region_fusion_20261120.py'

def train_names():
    root=DATA/'train'
    used=set((STAGE1/'fit_images_20261120.txt').read_text().splitlines())
    bins={}
    for item in json.loads((root/'image_annotations.json').read_text())['annotations']:
        name=Path(item['file_name']).stem
        if name not in used:
            bins.setdefault(bool(item['labels']['special']['fog']),[]).append(name)
    rng=np.random.default_rng(SEED+1)
    return sorted(n for fog,k in [(True,128),(False,256)] for n in
                  rng.choice(sorted(bins[fog]),min(k,len(bins[fog])),replace=False).tolist())

def main():
    torch.manual_seed(SEED)
    cv2.setNumThreads(1)
    OUT.mkdir(exist_ok=True)
    cfg=mmcv.Config.fromfile(CFG);import_modules_from_strings(**cfg.custom_imports)
    model=init_segmentor(cfg,str(STAGE1/'SegMAN_B_fusion_20261120.pth'))
    model.requires_grad_(False)
    pipe=Compose([LoadImage()]+cfg.data.test.pipeline[1:])
    @torch.no_grad()
    def infer(path):
        batch=scatter(collate([pipe(dict(img=str(path)))],samples_per_gpu=1),[torch.device('cuda:0')])[0]
        return model.evidence(batch['img'],batch['img_metas'])
    names=train_names()
    (OUT/'train_images_20261120.txt').write_text('\n'.join(names)+'\n')
    rows=[[],[]];labels=[[],[]]
    for i,name in enumerate(names):
        x,m,b=infer(DATA/'train/images'/(name+'.jpg'))
        with torch.no_grad():
            pred=ObstacleFusion20261120.classify(model,x,m,b)[0].cpu().numpy()
        ids,eligible,feat=component_features(pred,x[0].cpu().numpy(),b[0].cpu().numpy())
        gt=np.asarray(Image.open(DATA/'train/semantic_masks'/(name+'.png')))
        if len(eligible):
            valid=np.bincount(ids.ravel(),weights=(gt<3).ravel()).clip(1)
            water=np.bincount(ids.ravel(),weights=(gt==1).ravel())[eligible]/valid[eligible]
            obstacle=np.bincount(ids.ravel(),weights=(gt==0).ravel())[eligible]/valid[eligible]
            # A partially covered boat should be protected; ambiguous components are omitted.
            selected=(water>=.95)|(obstacle>=.30)
            split=int(int.from_bytes(hashlib.sha256(name.rsplit('_',1)[0].encode()).digest()[:4],'big')%5==0)
            rows[split].extend(feat[selected]);labels[split].extend((obstacle[selected]>=.30).astype('float32'))
        if i%64==0:print('train proposals',i+1,len(rows[0]),len(rows[1]),flush=True)
    fit,cal=[torch.tensor(np.asarray(r),device='cuda') for r in rows]
    y,cy=[torch.tensor(np.asarray(r),device='cuda') for r in labels]
    assert min(y.sum(),(1-y).sum(),cy.sum(),(1-cy).sum())>=8
    head=model.region_keep;head.requires_grad_(True)
    opt=torch.optim.AdamW(head.parameters(),lr=.006,weight_decay=.01)
    for _ in range(500):
        ix=torch.randint(len(fit),(512,),device='cuda')
        logits=head(fit[ix]).flatten()
        loss=F.binary_cross_entropy_with_logits(logits,y[ix])
        opt.zero_grad();loss.backward();opt.step()
    with torch.no_grad():
        keep=head(cal).flatten().sigmoid()
        # Training-only sequence holdout: protect at least 92% of labeled obstacle proposals.
        model.keep_cutoff.copy_(torch.quantile(keep[cy==1],.08).clamp(max=.5))
        print('fit/cal positive and total',int(y.sum()),len(y),int(cy.sum()),len(cy),
              'cutoff',float(model.keep_cutoff),'false proposals rejected',int(((cy==0)&(keep<model.keep_cutoff)).sum()),flush=True)
        pt=OUT/'SegMAN_B_region_20261120.pth'
        torch.save(dict(state_dict=model.state_dict(),meta=dict(CLASSES=model.CLASSES,PALETTE=model.PALETTE)),pt.with_suffix('.partial'))
        pt.with_suffix('.partial').replace(pt)
        val=DATA/'val'
        path=OUT/'region_20261120.zip'
        with ZipFile(path.with_suffix('.partial'),'w') as z:
            for name in (val/'image_list.txt').read_text().splitlines():
                mask=model.classify(*infer(val/'images'/(name+'.jpg')))[0].byte().cpu().numpy()
                buf=BytesIO();Image.fromarray(mask).save(buf,format='PNG')
                z.writestr(name+'.png',buf.getvalue())
        with ZipFile(path.with_suffix('.partial')) as z:assert len(z.namelist())==198 and z.testzip() is None
        path.with_suffix('.partial').replace(path)
if __name__=='__main__':main()
