"""Re-render saved prediction masks over the original photographs without running inference."""
import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_STORED

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from photo_overlay_261129 import COLORS, DEFAULT_OPACITY, photo_overlay

RUN = Path('outputs/segman_native_detail_261129')
SOURCE = Path('data/my_images')
RESAMPLE = getattr(Image, 'Resampling', Image)


def font(size):
    for p in ('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
              '/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc'):
        if Path(p).is_file():
            return ImageFont.truetype(p, size), True
    return ImageFont.truetype('DejaVuSans.ttf', size), False


def compare(original, overlay, name):
    w = min(1180, original.width, max(1, round(original.width * 840 / original.height)))
    h = max(1, round(original.height * w / original.width))
    full_w = max(920, 2*w + 36)
    page = Image.new('RGB', (full_w, h+118), 'white')
    draw = ImageDraw.Draw(page)
    title, cn = font(22)
    small, _ = font(18)
    left = (full_w-2*w-12)//2
    draw.text((left, 5), name, font=title, fill='#153042')
    names = ('原图', '原图叠加预测') if cn else ('Original', 'Prediction on original')
    for i, (im, label) in enumerate(zip((original, overlay), names)):
        x = left+i*(w+12)
        draw.text((x, 37), label, font=small, fill='#263d4e')
        page.paste(im.resize((w,h), RESAMPLE.LANCZOS), (x,68))
    legend = ('障碍物', '水面', '天空') if cn else ('Obstacle', 'Water', 'Sky')
    x, y = left, h+81
    for color, label in zip(COLORS, legend):
        draw.rectangle((x,y+4,x+18,y+19), fill=color)
        draw.text((x+26,y-1),label,font=small,fill='#263d4e')
        x += 124
    return page


def pdf(paths, dest):
    # Reopen compressed pages lazily to avoid keeping full-resolution photographs in RAM.
    first = Image.open(paths[0])
    others = [Image.open(p) for p in paths[1:]]
    try:
        tmp = dest.with_suffix('.partial')
        first.save(tmp,format='PDF',save_all=True,append_images=others,resolution=130,quality=93)
        os.replace(tmp,dest)
    finally:
        for page in [first,*others]:
            page.close()


def export(kind, opacity):
    gallery = RUN/f'myimages_{kind}_261129'
    entries = json.loads((gallery/'manifest_261129.json').read_text())['images']
    unmatched = set(json.loads((RUN/f'gallery_review_{kind}_261129.json').read_text())['photos'])
    out = RUN/f'photo_overlays_{kind}_261129'
    out.mkdir(exist_ok=True)
    names = [r['image'] for r in entries]
    if len(names) != len(set(names)) or not unmatched.issubset(names):
        raise ValueError('Photo and review manifests disagree')
    dest = out/'overlays_261129.zip'
    archive_tmp = dest.with_suffix('.partial')
    with TemporaryDirectory(dir=out) as tmpdir, ZipFile(archive_tmp, 'w', ZIP_STORED) as archive:
        pages = {}
        for i, entry in enumerate(entries):
            name = entry['image']
            with Image.open(SOURCE/name) as im:
                original = ImageOps.exif_transpose(im).convert('RGB')
            with Image.open(gallery/entry['mask']) as im:
                mask = np.array(im)
            if original.size != (entry['width'],entry['height']) or mask.shape != original.size[::-1]:
                raise ValueError(f'Image/mask geometry mismatch for {name}')
            if np.bincount(mask.ravel(),minlength=3).tolist() != entry['class_pixels']:
                raise ValueError(f'Class counts differ for {name}')
            overlay = photo_overlay(original, mask, opacity)
            path = out/'images'/(name+'.overlay.jpg')
            path.parent.mkdir(parents=True,exist_ok=True)
            temp = path.with_suffix('.partial')
            overlay.save(temp,format='JPEG',quality=96,subsampling=0)
            os.replace(temp,path)
            with Image.open(path) as check:
                if check.size != original.size or check.mode!='RGB':raise ValueError(name)
                check.verify()
            archive.write(path, path.relative_to(out/'images').as_posix())
            page = compare(original, overlay, name)
            page_path = Path(tmpdir)/f'{i:03}.jpg'
            page.save(page_path, quality=94,subsampling=0)
            page.close()
            pages[name] = page_path
        pdf([pages[k] for k in names if k in unmatched], out/'external_comparisons_261129.pdf')
        pdf([pages[k] for k in names], out/'all_comparisons_261129.pdf')
    with ZipFile(archive_tmp) as z:
        if z.testzip() is not None or set(z.namelist())!={n+'.overlay.jpg' for n in names}:
            raise IOError('Overlay ZIP verification failed')
    os.replace(archive_tmp, dest)
    record = dict(model=kind,source_masks=str(gallery/'masks'),photos=len(names),external_photos=len(unmatched),
                  opacity=opacity,colors=COLORS,format='full-resolution RGB JPG over EXIF-oriented source',
                  zip_bytes=dest.stat().st_size)
    summary = RUN/f'photo_overlays_{kind}_261129.json'
    tmp = summary.with_suffix('.partial')
    tmp.write_text(json.dumps(record,ensure_ascii=False,indent=2));os.replace(tmp,summary)
    print(json.dumps(record),flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--kind',choices=['native','anchor'],default='native')
    ap.add_argument('--opacity',type=float,default=DEFAULT_OPACITY)
    args = ap.parse_args()
    export(args.kind,args.opacity)
