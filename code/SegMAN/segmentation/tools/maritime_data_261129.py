"""Train-only source/sequence stratification and aligned four-class supervision."""
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from dino_maritime_261129 import ROOT

H, W = 392, 588
SOURCE_PROB = {'inhouse': .27, 'yt': .26, 'davimar': .10, 'orca': .09,
               'mit': .08, 'smd': .08, 'mastr': .12}
SEED = 261129


def source(n):
    return 'yt' if n.startswith('yt') else n.split('_')[0]


def group(n):
    if source(n) == 'yt':
        return n.split('_')[0]
    if n.startswith('orca_usv_inland_'):
        return n.rsplit('_', 2)[0]
    return n.rsplit('_', 1)[0]


def stable(n):
    return hashlib.sha256(('261129/' + n).encode()).hexdigest()


def make_split():
    names = (ROOT / 'train/image_list.txt').read_text().splitlines()
    groups = defaultdict(lambda: defaultdict(list))
    for n in names:
        groups[source(n)][group(n)].append(n)
    held = set()
    calibration = []
    for src, videos in sorted(groups.items()):
        if src == 'mastr':
            continue
        ordered = sorted(videos, key=stable)
        for vid in ordered[:max(1, round(len(ordered) * .14))]:
            held.add(vid)
        # Round-robin by video prevents one long sequence filling a whole source.
        clips = [sorted(videos[g], key=stable) for g in ordered if g in held]
        pool = [clip[i] for i in range(max(map(len, clips))) for clip in clips if i < len(clip)]
        calibration.extend(pool[:24])
    fit = sorted(n for n in names if group(n) not in held)
    assert not {group(n) for n in fit}.intersection(group(n) for n in calibration)
    return {'fit': fit, 'calibration': sorted(calibration), 'excluded_groups': sorted(held)}


def geometry(h, w, out_h, out_w):
    scale = min(out_h / h, out_w / w)
    return max(1, round(h * scale)), max(1, round(w * scale))


def letterbox(img, height, width, interpolation, value):
    h, w = geometry(*img.shape[:2], height, width)
    resized = cv2.resize(img, (w, h), interpolation=interpolation)
    return cv2.copyMakeBorder(resized, 0, height-h, 0, width-w, cv2.BORDER_CONSTANT, value=value)


class MaritimeCrops(Dataset):
    def __init__(self, fit, count):
        self.root = ROOT / 'train'
        records = json.loads((self.root / 'panoptic_annotations.json').read_text())
        things = {c['id'] for c in records['categories'] if c['isthing']}
        self.items = {Path(a['file_name']).stem: [s for s in a['segments_info'] if s['category_id'] in things]
                      for a in records['annotations']}
        self.flags = {Path(a['file_name']).stem for a in json.loads(
            (self.root / 'image_annotations.json').read_text())['annotations'] if a['labels']['special']['fog']}
        with Path('data/MaTianTrain/manifest_20261120.csv').open() as f:
            self.fog = {Path(r['image']).stem: Path(r['fog']) for r in csv.DictReader(f)
                        if r['source'] == 'LaRS' and r['fog']}
        self.pools = defaultdict(lambda: defaultdict(list))
        self.pos = {n: [o for o in self.items[n] if not o.get('iscrowd') and o['area'] > 0] for n in fit}
        for n in fit:
            modes = ['any']
            if self.pos[n]:
                modes += ['objects']
            if n in self.flags:
                modes += ['fog']
            for mode in modes:
                self.pools[source(n), mode][group(n)].append(n)
        self.count = count

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        rng = np.random.default_rng(SEED + index)
        src = str(rng.choice(list(SOURCE_PROB), p=list(SOURCE_PROB.values())))
        mode = str(rng.choice(['objects', 'fog', 'any'], p=[.40, .16, .44]))
        pool = self.pools[src, mode] or self.pools[src, 'any']
        names = pool[rng.choice(list(pool))]
        n = names[rng.integers(len(names))]
        path = self.root / 'images' / (n + '.jpg')
        if n in self.fog and rng.random() < .25:
            path = self.fog[n]
        bgr = cv2.imread(str(path))
        if bgr is None:
            raise FileNotFoundError(path)
        sem = np.array(Image.open(self.root / 'semantic_masks' / (n + '.png')))
        h, w = sem.shape
        if bgr.shape[:2] != (h, w):
            bgr = cv2.resize(bgr, (w, h))
        x, y, cw, ch = 0, 0, w, h
        if mode == 'objects' or rng.random() < .29:
            z = rng.uniform(.72, 1.65)
            scale = min(w / W, h / H, 1 / z)
            cw, ch = max(1, round(W*scale)), max(1, round(H*scale))
            cx, cy = rng.uniform(0, w), rng.uniform(0, h)
            if mode == 'objects' and self.pos[n]:
                objs = self.pos[n]
                prob = np.array([max(o['area'], 10)**-.3 for o in objs])
                bx, by, bw, bh = objs[rng.choice(len(objs), p=prob/prob.sum())]['bbox']
                cx, cy = bx+bw/2, by+bh/2
            x = int(np.clip(cx - rng.uniform(.2, .8)*cw, 0, w-cw))
            y = int(np.clip(cy - rng.uniform(.2, .8)*ch, 0, h-ch))
        sl = np.s_[y:y+ch, x:x+cw]
        img = letterbox(bgr[sl][:, :, ::-1], H, W, cv2.INTER_LINEAR, (124, 116, 104))
        label = letterbox(sem[sl], H, W, cv2.INTER_NEAREST, 255)
        with Image.open(self.root / 'panoptic_masks' / (n + '.png')) as f:
            pan = np.array(f.crop((x, y, x+cw, y+ch)).convert('RGB'))
        pan = letterbox(pan, H, W, cv2.INTER_NEAREST, (0, 0, 0)).astype(np.int32)
        ids = pan[:, :, 0] + (pan[:, :, 1] << 8) + (pan[:, :, 2] << 16)
        weights = np.ones(label.shape, np.uint8)
        for obj in self.items[n]:
            inside = (ids == obj['id']) & (label == 0)
            if obj.get('iscrowd'):
                label[inside] = 255
            else:
                label[inside] = 3
                weights[inside] = np.clip(round(32 / max(obj['area'], 1)**.5), 2, 8)
        if rng.random() < .55:
            img = np.uint8(np.clip(img.astype(np.float32)*rng.uniform(.76, 1.23) + rng.uniform(-20, 20), 0, 255))
        if rng.random() < .5:
            img, label, weights = img[:, ::-1], label[:, ::-1], weights[:, ::-1]
        return (torch.from_numpy(img.transpose(2, 0, 1).copy()), torch.from_numpy(label.copy()),
                torch.from_numpy(weights.copy()))
