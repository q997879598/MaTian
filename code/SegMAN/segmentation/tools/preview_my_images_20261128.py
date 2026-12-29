"""Generate a qualitative three-class SegMAN gallery for the photographs in data/my_images."""
import json
import os
from pathlib import Path
from zipfile import ZipFile, ZIP_STORED, ZIP_DEFLATED

import cv2
import mmcv
import numpy as np
import torch
from mmcv.utils import import_modules_from_strings
from mmseg.apis import inference_segmentor, init_segmentor
from PIL import Image, ImageDraw, ImageFont, ImageOps

DATE = '20261128'
SOURCE = Path('data/my_images')
OUT = Path('outputs/my_images_pixel_' + DATE)
CFG = 'local_configs/segman/base/segman_b_pixel_maritime_20261128.py'
WEIGHTS = Path('outputs/segman_b_pixel_maritime_20261128/best_pixel_maritime_20261128.pth')
COLORS = [(247,195,37),(41,167,224),(90,75,164)]
PALETTE = [v for color in COLORS for v in color]+[0]*(768-9)
RESAMPLE = getattr(Image,'Resampling',Image)


def text_style(size):
    paths = ['/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
             '/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc',
             '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf']
    for index,path in enumerate(paths):
        if Path(path).is_file():
            return ImageFont.truetype(path,size),index<2
    return ImageFont.load_default(),False


def panels(name,original,overlay):
    font,cn=text_style(25); small,_=text_style(19)
    im1=original.copy();im1.thumbnail((850,680),RESAMPLE.LANCZOS)
    im2=overlay.resize(im1.size,RESAMPLE.LANCZOS)
    w,h=im1.size
    # Small source images stay at native resolution on their comparison pages.
    width=max(1150,2*w+54)
    page=Image.new('RGB',(width,h+120),'white')
    draw=ImageDraw.Draw(page); left=(width-2*w-14)//2
    draw.text((left,9),name,font=font,fill=(22,32,42))
    draw.text((left,48),'原图' if cn else 'Original',font=small,fill=(37,49,57))
    draw.text((left+w+14,48),'分割叠加' if cn else 'Prediction overlay',font=small,fill=(37,49,57))
    page.paste(im1,(left,78));page.paste(im2,(left+w+14,78))
    x=left; y=h+88
    labels=('障碍物','水面','天空') if cn else ('Obstacle','Water','Sky')
    for color,label in zip(COLORS,labels):
        draw.rectangle((x,y+2,x+19,y+18),fill=color)
        draw.text((x+27,y-3),label,font=small,fill=(37,49,57));x+=135
    return page


@torch.inference_mode()
def main():
    cv2.setNumThreads(1);torch.set_num_threads(2)
    images=sorted(p for p in SOURCE.rglob('*') if p.is_file() and p.suffix.lower() in
                  {'.jpg','.jpeg','.png','.bmp','.tif','.tiff','.webp'} and not any(s.startswith('.') for s in p.relative_to(SOURCE).parts))
    if not images:raise FileNotFoundError(SOURCE)
    cfg=mmcv.Config.fromfile(CFG)
    import_modules_from_strings(**cfg.custom_imports)
    model=init_segmentor(cfg,str(WEIGHTS),device='cuda:0').eval()
    OUT.mkdir(parents=True,exist_ok=True)
    records=[]
    for i,path in enumerate(images,1):
        relative=path.relative_to(SOURCE)
        with Image.open(path) as original:
            rgb=ImageOps.exif_transpose(original).convert('RGB')
        mask=np.asarray(inference_segmentor(model,cv2.cvtColor(np.asarray(rgb),cv2.COLOR_RGB2BGR))[0])
        if mask.shape!=(rgb.height,rgb.width) or not np.isin(mask,[0,1,2]).all():
            raise ValueError('Invalid predicted mask for '+str(relative))
        indexed=Image.fromarray(mask.astype(np.uint8),'P')
        indexed.putpalette(PALETTE)
        overlay=Image.blend(rgb,indexed.convert('RGB'),.44)
        saved={}
        for key,ext,im in [('mask','png',indexed),('overlay','jpg',overlay),('compare','jpg',panels(path.name,rgb,overlay))]:
            dest=OUT/key/relative.parent/(relative.name+'_'+DATE+'.'+ext)
            dest.parent.mkdir(parents=True,exist_ok=True)
            if ext=='jpg':im.save(dest,quality=89,subsampling=0)
            else:im.save(dest,optimize=False)
            saved[key]=dest.relative_to(OUT).as_posix()
        with Image.open(OUT/saved['mask']) as stored:
            if stored.mode!='P' or not np.array_equal(np.asarray(stored),mask):
                raise IOError('Saved mask differs from prediction')
        records.append(dict(source=relative.as_posix(),width=rgb.width,height=rgb.height,
                            class_pixels=np.bincount(mask.reshape(-1),minlength=3).tolist(),**saved))
        print(i,len(images),relative,flush=True)
    manifest=OUT/('manifest_'+DATE+'.json')
    manifest.write_text(json.dumps(dict(source=str(SOURCE),config=CFG,checkpoint=str(WEIGHTS),
                            palette=dict(obstacle=COLORS[0],water=COLORS[1],sky=COLORS[2]),images=records),
                            ensure_ascii=False,indent=2),encoding='utf-8')
    pages=[]
    try:
        for r in records:
            with Image.open(OUT/r['compare']) as im:pages.append(im.convert('RGB'))
        pdf=OUT/('my_images_gallery_'+DATE+'.pdf')
        pages[0].save(pdf,save_all=True,append_images=pages[1:],resolution=130.,quality=92,title='my_images | SegMAN')
    finally:
        for im in pages:im.close()
    selected=['0001_clear.jpg','0001_fog.jpg','IMG_20250915_121607.jpg','9bb54c25-d7dc-4446-9bbe-cb2028f14715.png']
    by_name={r['source']:r for r in records}
    shots=[by_name[n] for n in selected if n in by_name] or records[:4]
    thumbs=[]
    for r in shots:
        with Image.open(OUT/r['compare']) as im:
            thumb=im.convert('RGB');thumb.thumbnail((870,470),RESAMPLE.LANCZOS);thumbs.append(thumb)
    grid=Image.new('RGB',(max(im.width for im in thumbs),sum(im.height for im in thumbs)+8*(len(thumbs)-1)),'#d6dde0')
    y=0
    for im in thumbs:
        grid.paste(im,((grid.width-im.width)//2,y));y+=im.height+8
    preview=OUT/('my_images_preview_'+DATE+'.jpg');grid.save(preview,quality=91)
    package(manifest,pdf,preview)


def package(manifest,pdf,preview):
    records=json.loads(manifest.read_text(encoding='utf-8'))['images']
    archive=OUT/('my_images_results_'+DATE+'.zip')
    temp=archive.with_suffix('.partial')
    entries=[manifest,pdf,preview]+[OUT/r[k] for r in records for k in ('mask','overlay','compare')]
    with ZipFile(temp,'w') as z:
        for entry in entries:
            z.write(entry,entry.relative_to(OUT).as_posix(),ZIP_DEFLATED if entry==manifest else ZIP_STORED)
    with ZipFile(temp) as z:
        assert len(set(z.namelist()))==len(z.namelist())==3*len(records)+3 and z.testzip() is None
    os.replace(temp,archive)
    print('COMPLETE',len(records),'images, archive',archive.stat().st_size,flush=True)



if __name__=='__main__':main()
