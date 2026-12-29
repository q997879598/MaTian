"""Compare size-specific obstacle errors and sequence-bootstrap F1 on the same LaRS frames."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def read_csv(path):
    with path.open(newline='') as f:
        return {row['image']: row for row in csv.DictReader(f)}


def read_segments(path):
    obj = json.loads(path.read_text())
    rows = obj['frames'] if isinstance(obj,dict) else obj
    return {r['image_name']:r['segment_data'] for r in rows}


def f1(counts):
    tp,fp,fn = np.moveaxis(counts,-1,0)
    d = 2*tp+fp+fn
    return np.divide(200*tp,d,out=np.full(d.shape,np.nan,dtype=float),where=d!=0)


def summarize(names, rows, segments):
    bins = (16,32,64,128)
    counts = np.zeros((2,len(bins)+1,3),dtype=int)
    groups = defaultdict(lambda:np.zeros((2,3),dtype=int))
    for n in sorted(names):
        for i in (0,1):
            group = n.rsplit('_',1)[0]
            groups[group][i] += [int(rows[i][n][t]) for t in ('TP','FP','FN')]
            for r in segments[i][n]:
                k = int(np.searchsorted(bins,r['diagonal'],side='left'))
                label = ('TP','FP','FN').index(r['type'])
                counts[i,k,label] += 1
    seqs = np.asarray(list(groups.values()))
    if not np.array_equal(counts.sum(1),seqs.sum(0)):
        raise ValueError('Instance rows and frame totals disagree')
    rng = np.random.default_rng(20261128)
    samples = []
    for _ in range(40):
        sampled = seqs[rng.integers(len(seqs),size=(250,len(seqs)))].sum(1)
        score = f1(sampled)
        samples.extend(score[:,1]-score[:,0])
    ci = np.nanpercentile(samples,[2.5,97.5]).tolist()
    return dict(frames=len(names),sequences=len(seqs),size_upper_bounds=[*bins,None],
                column_order=['TP','FP','FN'],old_size_counts=counts[0].tolist(),
                new_size_counts=counts[1].tolist(),paired_sequence_F1_delta_95pct=ci)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--new-dir',type=Path,required=True)
    ap.add_argument('--old-dir',type=Path,default=Path('outputs/segman_b_joint_maritime_20261124/joint/scores/all'))
    ap.add_argument('--out',type=Path,required=True)
    args = ap.parse_args()
    dates=[d for d in ('20261128','20261127') if (args.new_dir/('frames_'+d+'.csv')).is_file()]
    if len(dates)!=1:
        raise ValueError('Missing or ambiguous dated frame results')
    date=dates[0]
    rows = [read_csv(args.old_dir/'frames.csv'),read_csv(args.new_dir/('frames_'+date+'.csv'))]
    segments=[read_segments(args.old_dir/'segments.json'),read_segments(args.new_dir/('segments_'+date+'.json'))]
    if not all(set(v)==set(rows[0]) for v in [rows[1],*segments]) or len(rows[0])!=198:
        raise ValueError('Expected the same 198 validation frames for both models')
    fog={n for n,row in rows[1].items() if row['fog'].lower() in {'true','1'}}
    if len(fog)!=12:
        raise ValueError('Unexpected fog subset size')
    result={k:summarize(names,rows,segments) for k,names in [('all',set(rows[0])),('fog',fog)]}
    args.out.write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
