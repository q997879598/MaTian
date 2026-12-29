"""Build a three-class aquatic subset from official ADE20K splits."""
from pathlib import Path
import os

import cv2
import numpy as np
from PIL import Image

SOURCE = Path('data/ADEChallengeData2016')
TARGET = Path('data/ADE_water_20261119')
WATER = [22, 27, 61, 129]  # raw (one-based) IDs: water, sea, river, lake


def load_examples(split, output):
    files = []
    for mask in sorted((SOURCE / 'annotations' / split).glob('*.png')):
        native = np.asarray(Image.open(mask))
        # Require a labeled sea, river or lake. Avoid pools and fountains.
        n = np.bincount(native.ravel(), minlength=256)
        if n[[27, 61, 129]].sum() < 0.02 * native.size or n[[105, 110, 114]].any():
            continue
        rgb = cv2.imread(str(SOURCE / 'images' / split / (mask.stem + '.jpg')))
        if rgb is None or rgb.shape[:2] != native.shape:
            raise ValueError(str(mask))
        ids = np.zeros(256, np.uint8)
        ids[WATER], ids[3], ids[[0, 28]] = 1, 2, 255
        label = ids[native]
        if split == 'training':
            h, w = label.shape
            scale = min(512 / w, 384 / h)
            size = (max(1, round(w * scale)), max(1, round(h * scale)))
            rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
            label = cv2.resize(label, size, interpolation=cv2.INTER_NEAREST)
            bottom, right = 384 - size[1], 512 - size[0]
            rgb = cv2.copyMakeBorder(rgb, 0, bottom, 0, right, cv2.BORDER_REPLICATE)
            label = cv2.copyMakeBorder(label, 0, bottom, 0, right, cv2.BORDER_CONSTANT, value=255)
        name = mask.stem
        if not cv2.imwrite(str(output / 'masks' / (name + '.png')), label):
            raise OSError(name)
        if split == 'training':
            # Both views share geometry; the second view has reduced contrast.
            rng = np.random.default_rng(int(name.split('_')[-1]))
            alpha = rng.uniform(0.55, 0.85)
            haze = np.clip(alpha * rgb + (1 - alpha) * rng.uniform(200, 245), 0, 255).astype(np.uint8)
            for suffix, img in [('_clear', rgb), ('_fog', haze)]:
                base = name + suffix
                if not cv2.imwrite(str(output / 'images' / (base + '.jpg')), img):
                    raise OSError(base)
                (output / 'masks' / (base + '.png')).symlink_to(name + '.png')
                files.append(base)
        else:
            (output / 'images' / (name + '.jpg')).symlink_to(
                (SOURCE / 'images' / split / (name + '.jpg')).resolve())
            files.append(name)
    if not files:
        raise ValueError(f'Empty ADE {split} split')
    (output / (split + '.txt')).write_text('\n'.join(files) + '\n')
    return len(files) // (2 if split == 'training' else 1)


if __name__ == '__main__':
    from tempfile import TemporaryDirectory
    cv2.setNumThreads(1)
    if TARGET.exists():
        print('Using existing', TARGET)
    else:
        with TemporaryDirectory(dir=TARGET.parent) as tmp:
            output = Path(tmp) / TARGET.name
            for folder in ['images', 'masks']:
                (output / folder).mkdir(parents=True)
            for split in ['training', 'validation']:
                print(split, load_examples(split, output), flush=True)
            os.rename(output, TARGET)
