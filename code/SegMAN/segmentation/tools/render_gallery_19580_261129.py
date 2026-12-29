"""Create the photo comparison PDF; requires reportlab and a Chinese TrueType font."""
from io import BytesIO
import json
import os
from pathlib import Path
import sys

from PIL import Image, ImageOps
import numpy as np

from archive_native_261129 import archive, fingerprint
from native_expert_261129 import RUN
from photo_overlay_261129 import photo_overlay, COLORS, DEFAULT_OPACITY
from train_maritime_261129 import write_json

OUT = RUN / 'real_photos_19580_261202'
SOURCE = Path('data/my_images')
ASSETS = OUT / 'pdf_resources'
sys.path.insert(0, str(ASSETS.resolve() / 'reportlab.zip'))
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader
from reportlab.lib.colors import HexColor, Color

PAGE_W = 860
MARGIN, GAP = 30, 14
PANEL = (PAGE_W - 2*MARGIN - GAP) / 2
INK, MUTED, LINE, ACCENT = '#142E36', '#526971', '#D8E2E3', '#197066'
FONT = 'GallerySC'
RESAMPLE = getattr(Image, 'Resampling', Image)


def make_pages(entries):
    photos = [e for e in entries if e['possible_match'] is False]
    photos.sort(key=lambda e:(not e['name'].startswith('IMG_'),e['name']))
    other = [e for e in entries if e['possible_match'] is None]
    pages = [('实景照片', [e]) for e in photos] + [('图库照片', [e]) for e in other]
    groups = {}
    for e in sorted(entries,key=lambda e:e['name']):
        if e['possible_match'] is True:
            stem = Path(e['name']).stem
            prefix = stem.rsplit('_',1)[0] if stem.endswith(('_clear','_fog')) else stem
            groups.setdefault(prefix,[]).append(e)
    pages.extend(('MaSTr 场景对照', rows) for rows in groups.values())
    if sorted(e['name'] for _,group in pages for e in group) != sorted(e['name'] for e in entries):
        raise ValueError('Missing or repeated photos')
    return pages


def text(c,x,y,label,size,color=INK,right=False):
    c.setFillColor(HexColor(color))
    c.setFont(FONT,size)
    if right:c.drawRightString(x,y,label)
    else:c.drawString(x,y,label)


def jpeg(image):
    buf = BytesIO()
    image.save(buf,format='JPEG',quality=89,subsampling=0,optimize=True)
    buf.seek(0)
    return ImageReader(buf)


def panel_pair(entry):
    source = SOURCE / entry['name']
    mask_path = OUT / entry['mask']
    if fingerprint(source) != entry['source_sha256'] or fingerprint(mask_path)!=entry['mask_sha256']:
        raise ValueError('Photo or mask has changed')
    with Image.open(source) as src:
        image = ImageOps.exif_transpose(src).convert('RGB')
    with Image.open(mask_path) as m:
        mask = np.array(m)
    if image.size!=(entry['width'],entry['height']) or mask.shape!=image.size[::-1]:
        raise ValueError('Misaligned prediction')
    if np.bincount(mask.ravel(),minlength=3).tolist()!=entry['pixels']:
        raise ValueError('Mask classes differ from inference record')
    overlay = photo_overlay(image,mask,DEFAULT_OPACITY)
    for im in (image,overlay):
        im.thumbnail((1560,1600),RESAMPLE.LANCZOS)
    return jpeg(image), jpeg(overlay)


def main():
    pdfmetrics.registerFont(TTFont(FONT,str(ASSETS/'gallery_sc.ttf')))
    entries = json.loads((OUT/'predictions_261202.json').read_text())['entries']
    pages = make_pages(entries)
    dest = OUT/'SegMAN_19580_my_images_261202.pdf'
    tmp = dest.with_suffix('.partial')
    c = canvas.Canvas(str(tmp),pagesize=(PAGE_W,500),pageCompression=1)
    c.setTitle('实景照片分割 | SegMAN #19580')
    c.setAuthor('SegMAN 海事分割项目')
    sections = set()
    listing = []
    for i,(section,rows) in enumerate(pages,1):
        heights=[min(410.,PANEL*r['height']/r['width']) for r in rows]
        h=88 + sum(31+height for height in heights) + 52 + 13*(len(rows)-1)
        c.setPageSize((PAGE_W,h))
        c.bookmarkPage('page'+str(i))
        if section not in sections:
            c.addOutlineEntry(section, 'page'+str(i),0,False)
            sections.add(section)
        c.addOutlineEntry(' / '.join(e['name'] for e in rows),'page'+str(i),1,False)
        text(c,MARGIN,h-34,section,21)
        text(c,PAGE_W-MARGIN,h-31,'SegMAN  /  #19580',13,ACCENT,True)
        desc={'实景照片':'未命中训练场景相似性筛查的图库照片',
              '图库照片':'新增照片，尚未做训练场景相似性筛查',
              'MaSTr 场景对照':'与训练参考场景相似的样例；晴雾配对按行排列'}[section]
        text(c,MARGIN,h-56,desc,10.5,MUTED)
        legend_x=PAGE_W-MARGIN-183
        for rgb,label,space in zip(COLORS,('障碍物','水面','天空'),(70,57,52)):
            c.setFillColor(Color(*[v/255 for v in rgb]));c.roundRect(legend_x,h-56,10,10,2,stroke=0,fill=1)
            text(c,legend_x+15,h-55,label,10,MUTED);legend_x+=space
        c.setStrokeColor(HexColor(LINE));c.line(MARGIN,h-68,PAGE_W-MARGIN,h-68)
        cursor=h-87
        for r,height in zip(rows,heights):
            name=r['name']
            text(c,MARGIN,cursor,name,12.3)
            text(c,PAGE_W-MARGIN,cursor,f"{r['width']} × {r['height']} px",9.5,MUTED,True)
            text(c,MARGIN,cursor-19,'原图',10,MUTED)
            text(c,MARGIN+PANEL+GAP,cursor-19,'原图叠加分割',10,ACCENT)
            width=height*r['width']/r['height']
            bottom=cursor-29-height
            pair=panel_pair(r)
            for j,im in enumerate(pair):
                x=MARGIN+j*(PANEL+GAP)+(PANEL-width)/2
                c.drawImage(im,x,bottom,width,height)
            cursor=bottom-15
        c.setStrokeColor(HexColor(LINE));c.line(MARGIN,36,PAGE_W-MARGIN,36)
        text(c,MARGIN,18,'颜色表示模型预测类别，底图保留原始纹理。',9.3,MUTED)
        text(c,PAGE_W-MARGIN,18,f'{i:02d} / {len(pages):02d}',10,MUTED,True)
        c.showPage()
        listing.append(dict(page=i,section=section,files=[r['name'] for r in rows]))
        print('page',i,len(pages),flush=True)
    c.save()
    os.replace(tmp,dest)
    record=dict(submission=19580,pdf=str(dest),sha256=fingerprint(dest),bytes=dest.stat().st_size,
                photos=len(entries),pages=listing,opacity=DEFAULT_OPACITY)
    write_json(RUN/'real_gallery_19580_261202.json',record)
    archive('realphoto19580ready','已使用榜首 #19580 对 my_images 全部照片重新推理；PDF 以原图半透明色叠加，并将 MaSTr 相似场景另列。'+
            f"{len(entries)} 张照片、{len(pages)} 页。PDF：{dest}，SHA-256 {record['sha256']}")
    print('ready',record['bytes'],record['sha256'],flush=True)


if __name__=='__main__':
    main()
