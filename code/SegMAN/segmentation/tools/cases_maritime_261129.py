"""Illustrate two errors selected from the submitted baseline before inspecting the hybrid."""
from pathlib import Path
import csv
import json

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from dino_maritime_261129 import PARENT, ROOT, RUN
from predict_maritime_261129 import MaritimeInference
from train_maritime_261129 import write_json


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    root = ROOT/'val'
    flags = {Path(a['file_name']).stem:a['labels'] for a in json.loads((root/'image_annotations.json').read_text())['annotations']}
    pan = json.loads((root/'panoptic_annotations.json').read_text())
    things = {c['id'] for c in pan['categories'] if c['isthing']}
    anns = {Path(a['file_name']).stem:a['segments_info'] for a in pan['annotations']}
    with (PARENT.parent/'frames_20261128.csv').open() as f:
        rows = {a['image']:a for a in csv.DictReader(f)}
    data = json.loads((PARENT.parent/'segments_20261128.json').read_text())
    segs = {a['image_name']:a['segment_data'] for a in (data['frames'] if isinstance(data,dict) else data)}
    candidates = []
    for n,labels in flags.items():
        if labels['special']['fog']:
            dyn = [o for o in anns[n] if o['category_id'] in things]
            marks = [o for o in segs[n] if o['type'] in ('TP','FN')]
            assert len(dyn)==len(marks)
            for o,m in zip(dyn,marks):
                assert o['category_id']==m['category_id'] and o['area']==m['area']
                if m['type']=='FN' and m['diagonal']<=16:
                    candidates.append((o['area'],n,o['bbox']))
    _,fog_name,fog_box = max(candidates)
    reflect = max((n for n,l in flags.items() if l['reflections']=='heavy'),key=lambda n:(int(rows[n]['FP']),n))
    method = json.loads((RUN/'calibration_261129.json').read_text())['selected']
    model = MaritimeInference()
    canvas = Image.new('RGB',(1040,500),'white')
    draw = ImageDraw.Draw(canvas)
    font_path = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
    font = ImageFont.truetype(font_path,16) if Path(font_path).exists() else ImageFont.load_default()
    for j,title in enumerate(['RGB crop','Ground truth','SegMAN #19569','SegMAN + DINOv2']):
        draw.text((8+260*j,7),title,fill='#152936',font=font)
    info = []
    for i,n in enumerate([fog_name,reflect]):
        path = root/'images'/(n+'.jpg')
        rgb = cv2.imread(str(path))[:,:,::-1]
        sem = np.array(Image.open(root/'semantic_masks'/(n+'.png')))
        ev = model.evidence(path)
        base,new = (model.mask(*ev,k) for k in ('parent',method))
        if i==0:
            x,y,bw,bh = fog_box
            why = 'fog / tiny missed obstacle'
        else:
            inner = cv2.erode((sem==1).astype(np.uint8),np.ones((15,15),np.uint8))
            _,_,stats,_ = cv2.connectedComponentsWithStats(((base==0)&(inner>0)).astype(np.uint8))
            best = stats[1:][np.argmax(stats[1:,cv2.CC_STAT_AREA])]
            x,y,bw,bh = map(int,best[:4])
            why = 'heavy reflections / false obstacle pixels in annotated water'
        h,w = sem.shape
        cw = min(w,max(96,min(360,3*max(bw,bh))))
        ch = min(h,round(cw*.67))
        ox = int(np.clip(x+bw/2-cw/2,0,w-cw))
        oy = int(np.clip(y+bh/2-ch/2,0,h-ch))
        sl = np.s_[oy:oy+ch,ox:ox+cw]
        for j,mask in enumerate([None,sem,base,new]):
            panel = rgb[sl].copy()
            if mask is not None:
                active = mask[sl]==0
                panel[active] = (.25*panel[active]+.75*np.array([255,60,108])).astype(np.uint8)
            im = Image.fromarray(panel).resize((254,170),Image.Resampling.NEAREST)
            canvas.paste(im,(6+j*260,64+i*216))
        draw.text((8,38+i*216),f'{i+1}. {n}   |   {why}',fill='#152936',font=font)
        info.append(dict(image=n,reason=why,box_xywh=list(map(int,[x,y,bw,bh])),crop_xywh=[ox,oy,cw,ch],
                         old_obstacle_pixels_in_box=int((base[y:y+bh,x:x+bw]==0).sum()),
                         new_obstacle_pixels_in_box=int((new[y:y+bh,x:x+bw]==0).sum())))
    draw.text((8,472),'Pink = pixels labeled as obstacle. Crops chosen from errors of the submitted baseline.',fill='#344c62',font=font)
    canvas.save(RUN/'error_examples_261129.png')
    write_json(RUN/'error_examples_261129.json',dict(method=method,examples=info))
    print('examples',info,flush=True)


if __name__=='__main__':
    main()
