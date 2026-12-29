"""Compare both weights with and without the water/sky prior on fixed splits."""
import csv
import json
from pathlib import Path

import cv2
import mmcv
import numpy as np
from mmcv.utils import import_modules_from_strings
from PIL import Image, ImageDraw, ImageOps

from mmseg.apis import inference_segmentor, init_segmentor

OUT = Path('outputs/segman_b_waterline_20261119')
OLD = Path('outputs/segman_b_paired_fog_20261118')
ADE = Path('data/ADE_water_20261119')
MASTR = Path('data/MaSTr1325_MIX')
PALETTE = np.uint8([[255, 40, 20], [0, 85, 235], [155, 155, 155]])
# Visually checked rectangles inside open water, normalized to oriented source
# image coordinates. They diagnose two known failures; they are not a test set.
WATER_PATCHES = {'IMG_20250915_093351': (.06, .82, .40, .90),
                 'IMG_20250915_121632': (.60, .58, .84, .70)}


def dataset_scores(model, root, names):
    cm = np.zeros((3, 3), np.int64)
    band_correct = band_total = 0
    small_found = small_total = 0
    speckles = 0
    for name in names:
        gt = np.asarray(Image.open(root / 'masks' / (name + '.png')))
        pred = inference_segmentor(model, str(root / 'images' / (name + '.jpg')))[0]
        valid = gt < 3
        cm += np.bincount(3 * gt[valid] + pred[valid], minlength=9).reshape(3, 3)
        # Pixels around either side of a labeled water/non-water interface;
        # exclude void-only transitions. Radius relative to image height.
        radius = max(1, round(gt.shape[0] * .01))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
        near_water = cv2.dilate((gt == 1).astype(np.uint8), kernel)
        near_other = cv2.dilate(((gt != 1) & valid).astype(np.uint8), kernel)
        belt = valid & (near_water != 0) & (near_other != 0)
        band_total += int(belt.sum())
        band_correct += int((belt & (pred == gt)).sum())
        if root == MASTR:
            n, regions, stats, _ = cv2.connectedComponentsWithStats((gt == 0).astype('uint8'), connectivity=8)
            sizes = stats[1:, cv2.CC_STAT_AREA]
            hits = np.bincount(regions[pred == 0], minlength=n)[1:]
            small_total += int((sizes <= 64).sum())
            small_found += int(((sizes <= 64) & (2 * hits >= sizes)).sum())
            n, regions, stats, _ = cv2.connectedComponentsWithStats(((pred == 0) & valid).astype('uint8'), connectivity=8)
            sizes = stats[1:, cv2.CC_STAT_AREA]
            over_water = np.bincount(regions[gt == 1], minlength=n)[1:]
            speckles += int(((sizes <= 64) & (sizes == over_water)).sum())
    iou = cm.diagonal() / (cm.sum(0) + cm.sum(1) - cm.diagonal())
    return dict(images=len(names), small_recall=small_found / small_total if small_total else None,
                water_speckles=speckles / len(names) if root == MASTR else None,
                confusion_gt_rows=cm.tolist(), mIoU=float(iou.mean()),
                obstacle_IoU=float(iou[0]), water_as_sky=float(cm[1, 2] / cm[1].sum()),
                boundary_accuracy=band_correct / band_total)


def personal_photos(model, dirname='my_images_20261119'):
    home = OUT / dirname
    for folder in ('masks', 'comparisons'):
        (home / folder).mkdir(parents=True, exist_ok=True)
    results, sheets = {}, []
    with (OLD / 'my_images_20261119/index_20261119.csv').open() as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        filename = Path(row['file'])
        rgb = ImageOps.exif_transpose(Image.open(Path('data/my_images') / filename)).convert('RGB')
        pred = inference_segmentor(model, cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR))[0]
        if pred.min() < 0 or pred.max() > 2:
            raise ValueError('Unexpected class ID')
        pred = pred.astype(np.uint8, copy=False)
        saved = home / 'masks' / (filename.stem + '.png')
        Image.fromarray(pred).save(saved)
        old_path = OLD / 'my_images_20261119/masks' / (filename.stem + '.png')
        old = np.asarray(Image.open(old_path))
        assert old.shape == pred.shape == (rgb.height, rgb.width)
        if filename.stem in WATER_PATCHES:
            left, top, right, bottom = WATER_PATCHES[filename.stem]
            roi = np.s_[int(top * rgb.height):int(bottom * rgb.height),
                        int(left * rgb.width):int(right * rgb.width)]
            results[filename.name] = dict(box=WATER_PATCHES[filename.stem],
                                          old_water=float((old[roi] == 1).mean()),
                                          new_water=float((pred[roi] == 1).mean()))
        rgb.thumbnail((500, 350))
        w, h = rgb.size
        tiles = [rgb]
        for mask in (old, pred):
            reduced = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
            tiles.append(Image.blend(rgb, Image.fromarray(PALETTE[reduced]), .52))
        canvas = Image.new('RGB', (3*w, h+24), 'white')
        for index, (title, tile) in enumerate(zip(('Original','20261118','20261119'), tiles)):
            canvas.paste(tile, (index*w, 24))
            ImageDraw.Draw(canvas).text((index*w+4, 5), title, fill='black')
        canvas.save(home / 'comparisons' / (filename.stem + '.jpg'), quality=90)
        if row['source'] == 'external':
            canvas.thumbnail((690, 210))
            sheets.append((filename.name, canvas))
    overview = Image.new('RGB', (1380, 235 * ((len(sheets)+1)//2)), 'white')
    draw = ImageDraw.Draw(overview)
    for i, (name, tile) in enumerate(sheets):
        x, y = (i % 2)*690, (i // 2)*235
        draw.text((x+4, y+2), name, fill='black')
        overview.paste(tile, (x, y+16))
    overview.save(home / 'external_comparison_20261119.jpg', quality=88)
    return results


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', choices=['old','new','control','multiscale','scales'], required=True)
    args = parser.parse_args()
    cfg = mmcv.Config.fromfile('local_configs/segman/base/segman_b_waterline_20261119.py')
    if args.weights in ('multiscale', 'scales'):
        cfg = mmcv.Config.fromfile(f'local_configs/segman/base/segman_b_waterline_{args.weights}_20261119.py')
    import_modules_from_strings(**cfg.custom_imports)
    ckpt = OLD / 'best_fog_mIoU_iter_28100.pth' if args.weights == 'old' else OUT / 'iter_400.pth'
    if args.weights == 'control':
        ckpt = Path('outputs/segman_b_waterline_control_20261119/iter_400.pth')
    model = init_segmentor(cfg, str(ckpt))
    splits = [(ADE, 'ade_water', (ADE / 'validation.txt').read_text().splitlines()),
              (MASTR, 'mastr_fog', [n for n in (MASTR / 'val_20261118.txt').read_text().splitlines()
                                    if n.endswith('_fog')])]
    scores = {}
    for ordered in ((True,) if args.weights in ('multiscale', 'scales') else (False, True)):
        model.decode_head.use_order = ordered
        scores[str(ordered)] = {}
        for root, name, ids in splits:
            scores[str(ordered)][name] = dataset_scores(model, root, ids)
            print(args.weights, ordered, name, scores[str(ordered)][name], flush=True)
    if args.weights == 'new':
        scores['photos'] = personal_photos(model)
    if args.weights in ('multiscale', 'scales'):
        scores['photos'] = personal_photos(model, f'my_images_{args.weights}_20261119')
    (OUT / ('metrics_' + args.weights + '_20261119.json')).write_text(json.dumps(scores, indent=2))
