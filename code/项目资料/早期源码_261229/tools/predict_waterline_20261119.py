"""Run the recommended geometry-aware SegMAN model on a folder of RGB photos."""
import argparse
from pathlib import Path

import cv2
import mmcv
import numpy as np
from mmcv.utils import import_modules_from_strings
from PIL import Image, ImageOps

from mmseg.apis import inference_segmentor, init_segmentor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path('data/my_images'))
    parser.add_argument('--output', type=Path, default=Path(
        'outputs/segman_b_waterline_20261119/my_images_scales_20261119'))
    parser.add_argument('--config', default='local_configs/segman/base/segman_b_waterline_scales_20261119.py')
    parser.add_argument('--checkpoint', default='outputs/segman_b_waterline_20261119/iter_400.pth')
    args = parser.parse_args()
    files = sorted(p for p in args.input.iterdir() if p.is_file() and
                   p.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'})
    if not files or len({p.stem for p in files}) != len(files):
        parser.error('Expected at least one image and unique image stems')
    cfg = mmcv.Config.fromfile(args.config)
    import_modules_from_strings(**cfg.custom_imports)
    model = init_segmentor(cfg, args.checkpoint)
    colors = np.uint8([[255, 40, 20], [0, 85, 235], [155, 155, 155]])
    for subdir in ['overlays', 'masks']:
        (args.output / subdir).mkdir(parents=True, exist_ok=True)
    for source in files:
        with Image.open(source) as im:
            rgb = ImageOps.exif_transpose(im).convert('RGB')
        mask = inference_segmentor(model, cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR))[0]
        if mask.shape != (rgb.height, rgb.width) or mask.min() < 0 or mask.max() > 2:
            raise ValueError(f'Unexpected segmentation for {source}')
        mask = mask.astype('uint8', copy=False)
        Image.fromarray(mask).save(args.output / 'masks' / (source.stem + '.png'))
        Image.blend(rgb, Image.fromarray(colors[mask]), .52).save(
            args.output / 'overlays' / (source.stem + '.jpg'), quality=90)
    print(f'Saved {len(files)} masks and overlays in {args.output}')


if __name__ == '__main__':
    main()
