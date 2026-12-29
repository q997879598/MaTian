"""Prepare independent LaRS experiments without writing into the published checkpoints."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

from model_261229 import SEG, check

VENDOR = Path('outputs/segman_b_dynamic_detail_20261124/lars_evaluator')
DATA = Path('data/LaRS_20261119')
MANIFEST = Path('data/MaTianTrain/manifest_20261120.csv')
BRANCHES = {
    'base': ('train_maritime_261129.py', 'outputs/segman_dino_recall_261129/dinov2_vitb14_261129.pth'),
    'large': ('train_native_261129.py', 'outputs/segman_native_detail_261129/dinov2_vitl14_261129.pth'),
}


def dataset(split):
    folder = SEG / DATA / split
    for f in ['image_list.txt', 'image_annotations.json', 'panoptic_annotations.json']:
        if not (folder / f).is_file():
            raise FileNotFoundError(folder / f)
    names = (folder / 'image_list.txt').read_text(encoding='utf8').splitlines()
    if len(names) != len(set(names)) or len(names) != {'train': 2605, 'val': 198}[split]:
        raise ValueError('Check the LaRS v1.0.0 image list for ' + split)
    for name in names:
        for sub, ext in [('images', '.jpg'), ('semantic_masks', '.png'), ('panoptic_masks', '.png')]:
            p = folder / sub / (name + ext)
            if not p.is_file():
                raise FileNotFoundError(p)
    print('OK', split, len(names), 'images and both mask types', flush=True)
    return names


def link(work, rel):
    source = SEG / rel
    dest = work / rel
    if not source.exists():
        raise FileNotFoundError(source)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.resolve() == source.resolve():
        return
    dest.symlink_to(source, target_is_directory=source.is_dir())


def train(args):
    dataset('train')
    script, backbone = BRANCHES[args.branch]
    work = args.out.resolve()
    if work == SEG or work in SEG.parents:
        raise ValueError('Use a separate experiment directory')
    work.mkdir(parents=True, exist_ok=True)
    with (SEG / MANIFEST).open(encoding='utf8', newline='') as fd:
        rows = [r for r in csv.DictReader(fd) if r['source'] == 'LaRS']
    if args.paired_fog:
        for r in rows:
            if r['fog'] and not (SEG / r['fog']).is_file():
                raise FileNotFoundError(SEG / r['fog'])
    else:
        for row in rows:
            row['fog'] = ''
    plan = {'branch': args.branch, 'paired_fog': args.paired_fog, 'seg': str(SEG)}
    record = work / 'experiment_261229.json'
    if record.exists():
        if json.loads(record.read_text()) != plan:
            raise ValueError('Refusing to reuse an incompatible run directory')
    elif any(work.iterdir()):
        raise ValueError('Choose a new directory for this run')
    else:
        record.write_text(json.dumps(plan, indent=2), encoding='utf8')
    for rel in [DATA, VENDOR, Path(backbone)]:
        link(work, rel)
    if args.paired_fog:
        link(work, Path('data/MaSTr1325_Fog'))
    (work / MANIFEST).parent.mkdir(exist_ok=True, parents=True)
    with (work / MANIFEST).open('w', encoding='utf8', newline='') as fd:
        writer = csv.DictWriter(fd, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print('Experiment', work, 'paired fog', sum(bool(r['fog']) for r in rows), flush=True)
    if not args.prepare_only:
        env = os.environ.copy()
        env['PYTHONPATH'] = os.pathsep.join(map(str, [SEG, SEG / 'tools']))
        env.setdefault('MPLBACKEND', 'Agg')
        subprocess.run([sys.executable, str(SEG / 'tools' / script)], cwd=work, env=env, check=True)


def evaluate(args):
    names = dataset('val')
    if args.prepare_only:
        return
    check()
    output = args.out.resolve()
    if output.exists():
        raise FileExistsError(output)
    os.chdir(SEG)
    sys.path[:0] = [str(SEG / 'tools'), str(SEG)]
    os.environ.setdefault('MPLBACKEND', 'Agg')
    import cv2
    import torch
    from eval_water_zoom_261129 import compare
    from supported_zoom_261129 import SupportedZoom
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('CUDA with BF16 support required')
    val, fog, frames = compare(SupportedZoom(), 'val', names, ['confirmed60'])
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open('x', encoding='utf8') as fd:
        json.dump(dict(validation=val, fog=fog, frames=frames), fd, indent=2)
    print('Saved', output)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest='action', required=True)
    tr = sub.add_parser('train')
    tr.add_argument('branch', choices=BRANCHES)
    tr.add_argument('--paired-fog', action='store_true')
    tr.add_argument('--out', type=Path, required=True)
    ev = sub.add_parser('val')
    ev.add_argument('--out', type=Path, default=Path('results_261229/val.json'))
    for parser in (tr, ev):
        parser.add_argument('--prepare-only', action='store_true')
    args = ap.parse_args()
    try:
        (train if args.action == 'train' else evaluate)(args)
    except (OSError, ValueError, RuntimeError) as exc:
        sys.exit(str(exc))
