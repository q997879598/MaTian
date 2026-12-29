"""Screen user-gallery evidence for reused training photographs, including paired fog renders."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import csv,hashlib

import cv2
import numpy as np

from native_expert_261129 import RUN
from train_maritime_261129 import write_json


def signature(path):
    image=cv2.imread(str(path),cv2.IMREAD_REDUCED_COLOR_4)
    if image is None:raise OSError(path)
    th=cv2.resize(image,(64,48),interpolation=cv2.INTER_AREA)
    gray=cv2.cvtColor(th,cv2.COLOR_BGR2GRAY)
    dh=cv2.resize(gray,(9,8),interpolation=cv2.INTER_AREA)
    feat=gray.astype(np.float32);feat-=feat.mean()
    return th,np.packbits(dh[:,1:]>dh[:,:-1]),feat.flatten()/max(np.linalg.norm(feat),1e-6),image.shape[1]/image.shape[0]


def main():
    cv2.setNumThreads(1)
    with Path('data/MaTianTrain/manifest_20261120.csv').open() as f:records=list(csv.DictReader(f))
    hashes=defaultdict(list);items=[]
    for r in records:
        hashes[r['sha256']].append(r['id'])
        items.append((r['id'],'original',Path(r['image'])))
        if r['fog']:items.append((r['id'],'paired_fog',Path(r['fog'])))
    photos=sorted(p for p in Path('data/my_images').rglob('*') if p.suffix.lower() in ('.jpg','.jpeg','.png'))
    query=[signature(p) for p in photos]
    lut=np.array([n.bit_count() for n in range(256)],np.uint8)
    near=defaultdict(list)
    with ThreadPoolExecutor(max_workers=2) as ex:
        for item,ref in zip(items,ex.map(signature,(row[2] for row in items))):
            rid,kind,path=item;color,bits,feat,ratio=ref
            for p,(other,qbits,qfeat,ar) in zip(photos,query):
                if abs(np.log(ar/ratio))>.055:continue
                hd=int(lut[qbits^bits].sum())
                if hd>8:continue
                mae=float(np.abs(other.astype(np.int16)-color).mean())
                corr=float(np.dot(feat,qfeat))
                if mae<=5 or corr>=.98:
                    near[p.name].append(dict(record=rid,variant=kind,hamming=hd,mae=round(mae,3),gray_correlation=round(corr,5)))
    rows=[]
    for p in photos:
        exact=hashes.get(hashlib.sha256(p.read_bytes()).hexdigest(),[])
        matches=sorted(near[p.name],key=lambda r:r['mae'])
        rows.append(dict(file=p.name,exact_original_sha256=exact,appearance_candidates=matches[:5]))
    result=dict(photos=len(photos),references=len(items),exact_original_matches=sum(bool(r['exact_original_sha256']) for r in rows),
                possible_shared_composition=sum(bool(r['appearance_candidates']) for r in rows),
                method='Aspect log ratio <= .055, grayscale dHash Hamming <= 8 and (64x48 color MAE <= 5 or grayscale correlation >= .98). Candidates require visual review.',rows=rows)
    write_json(RUN/'myimages_training_overlap_261129.json',result)
    print('gallery/fit screen',result['photos'],result['references'],result['exact_original_matches'],result['possible_shared_composition'])
    print([(r['file'],r['appearance_candidates'][0]['record']) for r in rows if r['appearance_candidates']])


if __name__=='__main__':main()
