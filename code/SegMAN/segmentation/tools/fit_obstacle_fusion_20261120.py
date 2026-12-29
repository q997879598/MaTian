"""Fit an obstacle-only residual and scalar control on LaRS training imagery."""
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile
from contextlib import ExitStack

import mmcv
from mmcv.parallel import collate, scatter
from mmcv.utils import import_modules_from_strings
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from mmseg.apis import init_segmentor
from mmseg.apis.inference import LoadImage
from mmseg.datasets.pipelines import Compose

DATA = Path('data/LaRS_20261119')
OUT = Path('outputs/segman_b_obstacle_fusion_20261120')
INITIAL = 'outputs/segman_b_matian_20261120/MaTianTrain_SegMAN_B_20261120.pth'
CONFIG = 'local_configs/segman/base/segman_b_obstacle_fusion_20261120.py'
SEED = 20261120


def stratified_frames(root, rng):
    annotations = json.loads((root/'panoptic_annotations.json').read_text())['annotations']
    pan = {Path(a['file_name']).stem: a['segments_info'] for a in annotations}
    bins = {}
    for row in json.loads((root/'image_annotations.json').read_text())['annotations']:
        stem = Path(row['file_name']).stem
        dynamic = any(o['category_id'] >= 11 and not o.get('iscrowd') for o in pan[stem])
        key = (bool(row['labels']['special']['fog']), dynamic)
        bins.setdefault(key, []).append(stem)
    chosen = []
    for key, items in sorted(bins.items()):
        selected = rng.choice(sorted(items), min(64,len(items)), replace=False)
        chosen.extend(selected.tolist())
        print('train fog/dynamic',key,len(selected),flush=True)
    return sorted(chosen), pan


def sample_pixels(features, margin, target, dynamic, rng):
    # Give uncertain water, obstacles and regular background explicit representation.
    gt = target.ravel()
    score = margin.flatten().cpu().numpy()
    pools = [(dynamic.ravel() & (gt == 0),256), ((gt == 1) & (score > -3),256),
             ((gt == 0) & (score < 3),192), (gt < 3,512)]
    parts = []
    for mask, limit in pools:
        ids = np.flatnonzero(mask)
        if len(ids):
            parts.append(rng.choice(ids,min(limit,len(ids)),replace=False))
    indices = np.unique(np.concatenate(parts))
    return torch.cat((features.reshape(-1,6)[indices], margin.reshape(-1,1)[indices],
                      torch.from_numpy((gt[indices]==0).astype('float32')).cuda()[:,None]),1)


def export_validation(model, infer):
    root = DATA/'val'
    colors = {'fusion': model.classify, 'offset': None}
    files = (root/'image_list.txt').read_text().splitlines()
    with ExitStack() as stack:
        archives = {k:stack.enter_context(ZipFile(OUT/(k+'_20261120.partial'),'w')) for k in colors}
        for stem in files:
            x,m,b = infer(root/'images'/(stem+'.jpg'))
            masks = {'fusion':model.classify(x,m,b), 'offset':b.masked_fill(m+model.obstacle_calibration.offset>=0,0)}
            for k,pred in masks.items():
                buf = BytesIO()
                Image.fromarray(pred[0].byte().cpu().numpy()).save(buf,format='PNG')
                archives[k].writestr(stem+'.png',buf.getvalue())
    for k in colors:
        temp=OUT/(k+'_20261120.partial')
        with ZipFile(temp) as z:
            assert len(z.namelist())==len(files) and z.testzip() is None
        temp.replace(OUT/(k+'_20261120.zip'))


def main():
    OUT.mkdir(exist_ok=True)
    rng=np.random.default_rng(SEED)
    torch.manual_seed(SEED)
    cfg=mmcv.Config.fromfile(CONFIG)
    import_modules_from_strings(**cfg.custom_imports)
    model=init_segmentor(cfg,INITIAL)
    model.requires_grad_(False)
    head=model.obstacle_calibration
    head.requires_grad_(True)
    pipe=Compose([LoadImage()]+cfg.data.test.pipeline[1:])
    @torch.no_grad()
    def infer(path):
        batch=scatter(collate([pipe(dict(img=str(path)))],samples_per_gpu=1),[torch.device('cuda:0')])[0]
        return model.evidence(batch['img'],batch['img_metas'])

    root=DATA/'train'
    stems,pan=stratified_frames(root,rng)
    (OUT/'fit_images_20261120.txt').write_text('\n'.join(stems)+'\n')
    samples=[]
    for i,stem in enumerate(stems):
        gt=np.asarray(Image.open(root/'semantic_masks'/(stem+'.png')))
        rgb=np.asarray(Image.open(root/'panoptic_masks'/(stem+'.png')).convert('RGB'),dtype=np.int32)
        ids=rgb[:,:,0]+256*rgb[:,:,1]+65536*rgb[:,:,2]
        dyn=[o['id'] for o in pan[stem] if o['category_id']>=11 and not o.get('iscrowd')]
        x,m,_=infer(root/'images'/(stem+'.jpg'))
        samples.append(sample_pixels(x,m,gt,np.isin(ids,dyn),rng))
        if i%40==0:print('extracted',i+1,flush=True)
    data=torch.cat(samples)
    opt=torch.optim.AdamW(head.parameters(),lr=.004,weight_decay=.005)
    for step in range(400):
        batch=data[torch.randint(len(data),(2048,),device=data.device)]
        x,m,y=batch[:,:6],batch[:,6],batch[:,7]
        delta=head(x)
        # Penalize large departures from a strong initialized model.
        learned=F.binary_cross_entropy_with_logits(m+delta,y)+.008*delta.square().mean()
        constant=F.binary_cross_entropy_with_logits(m+head.offset,y)+.008*head.offset.square()
        opt.zero_grad()
        (learned+constant).backward()
        opt.step()
    print('train finished',len(data),'sampled pixels; offset',float(head.offset),flush=True)
    weights=OUT/'SegMAN_B_fusion_20261120.pth'
    torch.save(dict(state_dict=model.state_dict(),meta=dict(CLASSES=model.CLASSES,PALETTE=model.PALETTE)),weights.with_suffix('.partial'))
    weights.with_suffix('.partial').replace(weights)
    with torch.no_grad():export_validation(model,infer)
    print('validation predictions complete',flush=True)

if __name__=='__main__':
    main()
