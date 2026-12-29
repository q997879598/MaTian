"""Build MaTianTrain from official train frames, matched fog views and native ADE masks."""
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image

DATA = Path('data')
LARS = DATA / 'LaRS_20261119'
ADE = DATA / 'ADEChallengeData2016'
DEST = DATA / 'MaTianTrain'
cv2.setNumThreads(1)


def thumb(path):
    im = cv2.imread(str(path), cv2.IMREAD_REDUCED_COLOR_4)
    if im is None:
        raise ValueError(path)
    return cv2.resize(im, (32, 32), interpolation=cv2.INTER_AREA)


def signature(im):
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    block = cv2.dct(gray.astype(np.float32))[:8, :8].ravel()[1:]
    return int.from_bytes(np.packbits(block > np.median(block)).tobytes(), 'big')


def edges(path):
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    reduced = cv2.resize(gray.astype(np.float32), (256,192), interpolation=cv2.INTER_AREA)
    return (reduced - cv2.GaussianBlur(reduced, (0,0), 2)).ravel()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def difference(a, b):
    return float(np.abs(a.astype('int16') - b.astype('int16')).mean())


def link(source, target):
    target.symlink_to(os.path.relpath(source.resolve(), (DEST/target.parent.name).resolve()))


def save_csv(path, fields, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def build(out):
    for directory in ['images', 'masks', 'fog']:
        (out / directory).mkdir()
    refs = []
    for split in ['val', 'test']:
        for p in sorted((LARS / split / 'images').glob('*.jpg')):
            small = thumb(p)
            refs.append((signature(small), small, str(p)))
    ref_sha = {digest(Path(p)) for _, _, p in refs}
    attrs = {a['file_name']: a['labels'] for a in
             json.loads((LARS / 'train/image_annotations.json').read_text())['annotations']}
    entries, excluded, fog_skips = [], [], []
    seen = set()
    r = [p for p in sorted((LARS/'train/images').glob('*.jpg'))]
    names = sorted({n.removesuffix('_clear') for n in
                    (DATA/'ADE_water_20261119/training.txt').read_text().splitlines()
                    if n.endswith('_clear')})
    assert all(n.startswith('ADE_train_') for n in names)
    r.extend(ADE/'images/training'/f'{n}.jpg' for n in names)
    totals = Counter()
    lookup = np.zeros(256, np.uint8)
    lookup[[22, 27, 61, 129]], lookup[3], lookup[[0, 28]] = 1, 2, 255
    for source in r:
        is_ade = source.parent.parent.parent == ADE
        name = ('ade_' if is_ade else 'lars_') + source.stem
        small, sha = thumb(source), digest(source)
        h = signature(small)
        near = next((p for hh, im, p in refs if (h ^ hh).bit_count() <= 6 and difference(small, im) <= 6), '')
        if near or sha in ref_sha or sha in seen:
            excluded.append(dict(image=str(source), reason=near or 'exact_duplicate'))
            continue
        mask = (ADE/'annotations/training' if is_ade else LARS/'train/semantic_masks')/(source.stem+'.png')
        with Image.open(mask) as m, Image.open(source) as rgb:
            if m.size != rgb.size: raise ValueError(str(source))
            a = np.asarray(m)
        if is_ade:
            ids = [k for k in [27, 61, 129] if (a == k).any()]
            scene = '+'.join({27:'sea',61:'river',129:'lake'}[k] for k in ids)
            assert ids and a.max() <= 150
            a = lookup[a]
            Image.fromarray(a).save(out/'masks'/f'{name}.png')
        else:
            labels = attrs[source.name]
            scene = labels.get('scene_type') or 'unspecified'
            if labels['special']['fog']: totals['real_fog_frames'] += 1
            link(mask, out/'masks'/f'{name}.png')
        if a.ndim != 2 or not set(np.unique(a)).issubset({0,1,2,255}) or not (a<3).any():
            raise ValueError(f'Invalid label: {mask}')
        paired = ''
        if not is_ade and source.stem.startswith('mastr_'):
            key = source.stem[len('mastr_'):].rsplit('_',1)[0]
            clear = DATA/'MaSTr1325/images'/f'{key}.jpg'
            fog = DATA/'MaSTr1325_Fog/images'/f'{key}.jpg'
            if clear.exists() and fog.exists():
                cg, fg = edges(clear), edges(fog)
                alignment = np.dot(cg,fg) / max(1e-8, np.linalg.norm(cg)*np.linalg.norm(fg))
                mask_name = key + 'm.png'
                same_mask = digest(DATA/'MaSTr1325/masks'/mask_name) == digest(DATA/'MaSTr1325_Fog/masks'/mask_name)
                if difference(small,thumb(clear)) <= 9 and same_mask and alignment >= .60:
                    with Image.open(clear) as ci, Image.open(fog) as fi:
                        if ci.size != fi.size: raise ValueError(fog)
                    paired = str(fog)
                    link(fog,out/'fog'/f'{name}.jpg')
            if not paired: fog_skips.append(key)
        link(source, out/'images'/f'{name}.jpg')
        seen.add(sha)
        group = 'ADE20K' if is_ade else 'LaRS'
        totals[group] += 1
        totals['paired_fog'] += bool(paired)
        entries.append(dict(id=name,source=group,image=str(source),source_mask=str(mask),
                            fog=paired,scene=scene,sha256=sha))
    assert totals['LaRS'] and totals['ADE20K'] and totals['paired_fog']
    save_csv(out/'manifest_20261120.csv',list(entries[0]),entries)
    save_csv(out/'excluded_20261120.csv',['image','reason'],excluded)
    (out/'train_20261120.txt').write_text(''.join(e['id']+'\n' for e in entries))
    summary = dict(counts=dict(totals), independent_entries=len(entries), holdout_scanned=len(refs),
                   exclusions=len(excluded), unmatched_fog_ids=fog_skips,
                   scenes=dict(Counter(e['source']+'/'+e['scene'] for e in entries)))
    (out/'audit_20261120.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    if DEST.exists():
        print((DEST/'audit_20261120.json').read_text())
    else:
        with TemporaryDirectory(dir=DATA) as tmp:
            out = Path(tmp)/DEST.name
            out.mkdir()
            build(out)
            out.rename(DEST)

