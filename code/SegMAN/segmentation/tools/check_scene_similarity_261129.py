"""Screen fit/calibration and task train/validation for visually near-identical compositions."""
from concurrent.futures import ThreadPoolExecutor
import json

import cv2
import numpy as np

from dino_maritime_261129 import ROOT, RUN
from train_maritime_261129 import write_json


def signature(item):
    split,n = item
    p = ROOT/split/'images'/(n+'.jpg')
    small = cv2.imread(str(p),cv2.IMREAD_REDUCED_COLOR_8)
    if small is None:
        raise ValueError(p)
    color = cv2.resize(small,(64,48),interpolation=cv2.INTER_AREA)
    lum = cv2.cvtColor(cv2.resize(color,(9,8),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)
    dhash = np.packbits(lum[:,1:] > lum[:,:-1])
    return color, dhash


def screen(names_a, names_b, colors, hashes):
    lookup = np.array([i.bit_count() for i in range(256)],np.uint8)
    all_hash = np.stack([hashes[n] for n in names_a])
    matches = []
    for n in names_b:
        distance = lookup[np.bitwise_xor(all_hash,hashes[n])].sum(1)
        for idx in np.flatnonzero(distance<=5):
            ref = names_a[idx]
            mae = np.abs(colors[n].astype(np.int16)-colors[ref]).mean()
            if mae<=5:
                matches.append(dict(query=n,reference=ref,hamming=int(distance[idx]),rgb_mae_0_255=round(float(mae),3)))
    return dict(query_frames=len(names_b),reference_frames=len(names_a),candidate_pairs=len(matches),
                query_frames_with_match=len({r['query'] for r in matches}),
                closest=sorted(matches,key=lambda r:r['rgb_mae_0_255'])[:20])


def main():
    cv2.setNumThreads(1)
    ns = {s:(ROOT/s/'image_list.txt').read_text().splitlines() for s in ('train','val')}
    assert not set(ns['train']) & set(ns['val'])
    seq = [(s,n) for s in ns for n in ns[s]]
    colors,hashes = {},{}
    with ThreadPoolExecutor(max_workers=2) as pool:
        for (_,n),(c,h) in zip(seq,pool.map(signature,seq)):
            colors[n],hashes[n] = c,h
    split = json.loads((RUN/'split_261129.json').read_text())
    data = dict(threshold='dHash Hamming <= 5 AND MAE across 64x48 RGB <= 5 on 0..255; a screening heuristic',
                train_vs_val=screen(ns['train'],ns['val'],colors,hashes),
                expert_fit_vs_cal=screen(split['fit'],split['calibration'],colors,hashes))
    write_json(RUN/'similarity_261129.json',data)
    print({k:(d['candidate_pairs'],d['query_frames_with_match'],d['closest'][:2]) for k,d in data.items() if isinstance(d,dict)})


if __name__=='__main__':
    main()
