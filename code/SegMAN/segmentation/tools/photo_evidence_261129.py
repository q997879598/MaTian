"""Separate personal photographs without a training-reference match for qualitative review."""
import argparse
import csv
import json
import os
from pathlib import Path
from PIL import Image,ImageDraw,ImageOps
from native_expert_261129 import RUN
from preview_my_images_20261128 import text_style
from train_maritime_261129 import write_json

RESAMPLE=getattr(Image,'Resampling',Image)


def qualify(kind):
    audit=json.loads((RUN/'myimages_training_overlap_261129.json').read_text())
    gallery=RUN/f'myimages_{kind}_261129'
    rows=json.loads((gallery/'manifest_261129.json').read_text())['images']
    by_name={r['file']:r for r in audit['rows']}
    selected=[r for r in rows if not by_name[Path(r['image']).name]['exact_original_sha256'] and
              not by_name[Path(r['image']).name]['appearance_candidates']]
    if not selected:raise ValueError('No photographs passed this matching screen')
    images=[Image.open(gallery/r['comparison']).convert('RGB') for r in selected]
    out=RUN/f'实景对照_{kind}_261129.pdf'
    tmp=out.with_suffix('.partial')
    try:images[0].save(tmp,format='PDF',save_all=True,append_images=images[1:],quality=91,resolution=125)
    finally:
        for img in images:img.close()
    os.replace(tmp,out)
    write_json(RUN/f'gallery_review_{kind}_261129.json',dict(qualitative_only=True,
               screen='No original file hash or thumbnail match was found under the declared screening thresholds.',
               photos=[r['image'] for r in selected],pdf=str(out)))
    print('unmatched photo gallery',kind,len(selected),out,flush=True)


def contact_sheet():
    audit=json.loads((RUN/'myimages_training_overlap_261129.json').read_text())
    rows=[r for r in audit['rows'] if r['appearance_candidates']]
    with Path('data/MaTianTrain/manifest_20261120.csv').open() as f:
        manifest={r['id']:r for r in csv.DictReader(f)}
    thumb=(134,85);tilew,tileh=300,128;cols=3
    sheet=Image.new('RGB',(cols*tilew,((len(rows)+cols-1)//cols)*tileh),'white')
    draw=ImageDraw.Draw(sheet);font,_=text_style(12)
    for i,r in enumerate(rows):
        x,y=(i%cols)*tilew,(i//cols)*tileh
        match=r['appearance_candidates'][0];ref=manifest[match['record']]
        ref_path=ref['image'] if match['variant']=='original' else ref['fog']
        draw.text((x+3,y+3),r['file']+' / training reference',font=font,fill='#153048')
        for j,p in enumerate((Path('data/my_images')/r['file'],Path(ref_path))):
            with Image.open(p) as img:sm=ImageOps.exif_transpose(img).convert('RGB')
            sm.thumbnail(thumb,RESAMPLE.LANCZOS);sheet.paste(sm,(x+4+j*143,y+24))
        draw.text((x+3,y+107),match['record'],font=font,fill='#34495a')
    sheet.save(RUN/'MaSTr场景核对_261129.jpg',quality=90)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('kind',choices=['anchor','native']);args=ap.parse_args()
    qualify(args.kind)
    if args.kind=='anchor':contact_sheet()
