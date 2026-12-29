"""Source mix, sequence grouping, error sizes and official leaderboard reference."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from dino_maritime_261129 import ROOT, PARENT, RUN
from maritime_data_261129 import SOURCE_PROB, group, make_split, source
from train_maritime_261129 import write_json


def mix(names):
    return dict(Counter(map(source,names)))


def main():
    official = {s:(ROOT/s/'image_list.txt').read_text().splitlines() for s in ('train','val','test')}
    with Path('data/MaTianTrain/manifest_20261120.csv').open() as f:
        manifest = list(csv.DictReader(f))
    old = json.loads(Path('outputs/segman_b_scale_refine_20261127/split_20261127.json').read_text())
    old_pool = json.loads(Path('outputs/segman_b_dynamic_detail_20261124/split_20261124.json').read_text())
    overlap = ({group(n) for n in old_pool['fit'] if source(n)=='yt'} &
               {group(n) for n in old_pool['calibration_pool'] if source(n)=='yt'})
    split = make_split()
    seg = json.loads((PARENT.parent/'segments_20261128.json').read_text())
    frames = seg['frames'] if isinstance(seg,dict) else seg
    names = {r['image_name'] for r in frames}
    assert names==set(official['val'])
    fog = {Path(a['file_name']).stem for a in json.loads((ROOT/'val/image_annotations.json').read_text())['annotations'] if a['labels']['special']['fog']}
    groups = defaultdict(lambda: defaultdict(Counter))
    for row in frames:
        n = row['image_name']
        for o in row['segment_data']:
            size = ('<=16','16-32','32-64','64-128','>128')[np.searchsorted([16,32,64,128],o['diagonal'])]
            for key in ['all',source(n),('fog' if n in fog else 'nonfog')]:
                groups[key]['total'][o['type']] += 1
                groups[key][size][o['type']] += 1
    print('error distributions',json.dumps({k:v['total'] for k,v in groups.items()}))
    data = dict(official_source_counts={k:mix(ns) for k,ns in official.items()},
                manifest=dict(rows=len(manifest),unique_image_hashes=len({r['sha256'] for r in manifest}),
                              by_source=dict(Counter(r['source'] for r in manifest)),fog_pairs=sum(bool(r['fog']) for r in manifest)),
                prior_calibration=mix(old['calibration']),prior_yt_groups_in_fit_and_holdout=sorted(overlap),
                new_fit=mix(split['fit']),new_calibration=mix(split['calibration']),sampling=SOURCE_PROB,
                source_and_size=groups,fog_validation_frames=len(fog),
                leaderboard=dict(url='https://macvi.org/leaderboard/surface/lars/semantic-segmentation',date='2026-11-29',
                                 order='Q, including repeated submissions',
                                 columns=['rank','id','method','Q','mu','Pr','Re','F1','mIoU'],
                                 rows=[[1,14424,'WaterFormer',84,80.4,81.8,89.6,85.5,98.2],
                                       [20,14189,'WaterFormer',76.6,78.9,74.9,82.3,78.4,97.6],
                                       [100,19569,'SegMAN-B Pixel Fusion',65.3,68.8,72.4,63.5,67.7,96.6]]))
    write_json(RUN/'audit_261129.json',data)
    print('new calibration',data['new_calibration'],'new fit',data['new_fit'],'old yt overlap',len(overlap))
    print('mixed',data['manifest'],'prior_cal',data['prior_calibration'])


if __name__=='__main__':
    main()
