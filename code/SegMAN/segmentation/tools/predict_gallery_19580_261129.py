"""Run the archived #19580 configuration on the EXIF-oriented my_images gallery."""
import hashlib
import json
import os
from pathlib import Path
import cv2
import numpy as np
import torch
from PIL import Image, ImageOps

from archive_native_261129 import fingerprint
from native_expert_261129 import RUN
from supported_zoom_261129 import SupportedZoom
from train_maritime_261129 import write_json

SOURCE = Path('data/my_images')
OUT = RUN / 'real_photos_19580_261202'
MASKS = OUT / 'masks'


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    manifest = json.loads((RUN / 'supported_zoom_blind_manifest_261129.json').read_text())
    spec = manifest['model']
    if spec['method'] != 'confirmed60' or manifest['compact_sha256'] != '3c4a20b8ddcb31dc7f317e669b08867b38eec03a18e4bc8bf64ac974f10b4a3f':
        raise ValueError('Submission manifest mismatch')
    for name, expected in spec['baseline']['weights'].items():
        if fingerprint(Path(name)) != expected:
            raise ValueError(f'Checkpoint mismatch: {name}')
    for name, expected in spec['source_sha256'].items():
        if fingerprint(Path('tools') / name) != expected:
            raise ValueError(f'Inference source mismatch: {name}')
    print('Verified submission model and weights', flush=True)
    sources = sorted(p for p in SOURCE.rglob('*') if p.suffix.lower() in {'.png','.jpg','.jpeg','.tif','.tiff','.webp','.bmp'})
    if not sources:
        raise ValueError('Photo folder is empty')
    earlier = json.loads((RUN/'myimages_training_overlap_261129.json').read_text())['rows']
    matches = {r['file']:bool(r['appearance_candidates']) for r in earlier}
    net = SupportedZoom()
    MASKS.mkdir(parents=True, exist_ok=True)
    rows = []
    for p in sources:
        name = p.relative_to(SOURCE).as_posix()
        with Image.open(p) as src:
            image = ImageOps.exif_transpose(src).convert('RGB')
        pixels = np.array(image)
        mask = net.predict(np.ascontiguousarray(pixels[:,:,::-1]), spec['method'])
        if mask.dtype != np.uint8 or mask.shape != pixels.shape[:2] or mask.max() > 2:
            raise ValueError(f'Mask geometry or classes: {name}')
        dest = MASKS / (name + '.png')
        dest.parent.mkdir(parents=True,exist_ok=True)
        tmp = dest.with_suffix('.partial')
        Image.fromarray(mask).save(tmp,format='PNG')
        os.replace(tmp,dest)
        rows.append(dict(name=name,source_sha256=fingerprint(p),mask=dest.relative_to(OUT).as_posix(),
                         mask_sha256=fingerprint(dest),width=image.width,height=image.height,
                         pixels=np.bincount(mask.ravel(),minlength=3).tolist(),possible_match=matches.get(name)))
        print(len(rows),len(sources),name,image.size,flush=True)
        del image, pixels, mask
    write_json(OUT/'predictions_261202.json',dict(submission=19580,method=spec['method'],model_hashes=spec['baseline']['weights'],entries=rows))


if __name__ == '__main__':
    main()
