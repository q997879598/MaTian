"""Assemble an offline page from verified, single-image #19580 predictions."""
import argparse
import base64
import io
import json
import os
from pathlib import Path
from zipfile import ZipFile
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
CACHE = Path('/root/autodl-tmp/SegMAN_recheck_261228/gallery.zip')
PAGE = HERE / 'System1228_261228.html'
NAMES = ['雾港作业区','远岸小目标','雾中多船','海面单船','港内泊位','码头与栈桥','近岸货船','港口航道','岸边双船','海岛与植被','浓雾大船','远处船影','低能见度船影']
# Illustrative horizon seeds, in percent of upright image height. Not calibration.
HORIZON = [55,57,52,46,59,44,47,47,30,46,56,49,67]
def uri(data, typ):
    return 'data:image/'+typ+';base64,'+base64.b64encode(data).decode('ascii')

def gallery(path):
    with ZipFile(path) as z:
        rows = json.loads(z.read('gallery.json'))
        assert len(rows)==28
        for j,r in enumerate(rows):
            assert r['index']==j+1 and r['source_ok'] and r['old_mask_ok']
            key=f'{j+1:02d}'
            with Image.open(io.BytesIO(z.read(key+r['suffix']))) as src:
                im=ImageOps.exif_transpose(src).convert('RGB')
            raw=z.read(key+'a.png')
            with Image.open(io.BytesIO(raw)) as mask:
                assert mask.mode=='L' and mask.size==im.size and mask.getextrema()[1]<=2
            size=im.size
            im.thumbnail((1680,1400),Image.Resampling.LANCZOS)
            dest=io.BytesIO()
            im.save(dest,'JPEG',quality=91,optimize=True)
            fog='fog' in r['name']
            title=NAMES[j] if j<13 else ('合成雾' if fog else '晴天')+'对照 · '+r['name'].split('_')[-2]
            yield dict(key=key,name=title,file=r['name'],size=size,match=bool(r['match']),
                       horizon=HORIZON[j] if j<13 else None,source='#19580',im=uri(dest.getvalue(),'jpeg'),mask=uri(raw,'png'))

def build(path=CACHE,out=PAGE):
    html=(HERE/'view_261228.html').read_text(encoding='utf8')
    for f in ['ui_261228.css','geometry_261228.js','app_261228.js']:
        html=html.replace('@@'+f+'@@',(HERE/f).read_text(encoding='utf8'))
    data=json.dumps(list(gallery(path)),ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c')
    assert '@@gallery@@' in html
    tmp=out.with_suffix('.html.part')
    tmp.write_text(html.replace('@@gallery@@',data),encoding='utf8')
    os.replace(tmp,out)
    print(out, out.stat().st_size)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--gallery',type=Path,default=CACHE)
    p.add_argument('--out',type=Path,default=PAGE)
    args=p.parse_args()
    build(args.gallery,args.out)
