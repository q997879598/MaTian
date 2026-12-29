"""Choose a zoom setting on training videos and test it once against the official submission model."""
import csv
import json
import time

import cv2
import torch

from archive_native_261129 import archive, fingerprint
from dino_maritime_261129 import ROOT
from eval_dynamic_detail_20261124 import evaluator, fog_names
from eval_native_261129 import paired_ci
from maritime_data_261129 import group
from native_expert_261129 import RUN
from pathlib import Path
from train_maritime_261129 import write_json
from train_native_261129 import score
from train_scale_refine_20261127 import annotations
from water_zoom_261129 import SETTINGS, WaterZoom


def compare(net, split, names, methods):
    root = ROOT / split
    engines = {k: evaluator(root) for k in methods}
    fog = fog_names(root) if split == 'val' else set()
    fog_engines = {k: evaluator(root) for k in methods} if fog else {}
    rows = []
    t0 = time.monotonic()
    for i, name in enumerate(names, 1):
        evidence = net.evidence(root / 'images' / (name + '.jpg'))
        sem, pan = annotations(root, name)
        for method, engine in engines.items():
            mask = net.mask(evidence, method)
            frame, _ = engine.evaluate_image(mask, sem, pan, engine.annotations[name], name)
            if name in fog:
                fe = fog_engines[method]
                fe.evaluate_image(mask, sem, pan, fe.annotations[name], name)
            rows.append(dict(image=name, video=group(name), method=method, fog=name in fog,
                             **{k: int(frame[k]) for k in ('TP','FP','FN')}))
        if i == 1 or i % 20 == 0 or i == len(names):
            print(split, i, len(names), round(time.monotonic()-t0, 1), flush=True)
    results = {k: score(engine) for k, engine in engines.items()}
    return results, {k: score(engine) for k, engine in fog_engines.items()}, rows


def improved(a, b):
    return (b['Q'] > a['Q'] and b['Re'] > a['Re'] and b['tiny_Re'] > a['tiny_Re']
            and b['tiny_F1'] >= a['tiny_F1'] and b['Pr'] >= a['Pr'] - 1.
            and b['WE_acc'] >= a['WE_acc'] - .5 and b['mIoU'] >= a['mIoU'] - .15)


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    manifest = json.loads((RUN / 'coarse_blind_manifest_261129.json').read_text())
    for path, digest in manifest['model']['weights'].items():
        if fingerprint(Path(path)) != digest:
            raise ValueError(f'Weight differs from submission: {path}')
    split = json.loads((RUN / 'split_native_261129.json').read_text())
    names = (ROOT / 'val/image_list.txt').read_text().splitlines()
    if len(names) != len(set(names)) or len(names) != 198:
        raise ValueError('Unexpected validation list')
    if set(map(group, split['fit'] + split['probe'])) & set(map(group, split['fusion'])):
        raise ValueError('Calibration overlaps training/probe videos of the native head')
    net = WaterZoom()
    calfile = RUN / 'water_zoom_calibration_261129.json'
    cal, _, _ = compare(net, 'train', split['fusion'], SETTINGS)
    eligible = [k for k in SETTINGS if improved(cal['submitted'], cal[k])]
    candidates = eligible or [k for k in SETTINGS if k != 'submitted']
    chosen = max(candidates, key=lambda k: cal[k]['Q'])
    write_json(calfile, dict(frames=len(split['fusion']), scores=cal, eligible=eligible, chosen=chosen,
                             configurations=SETTINGS, weights=manifest['model']['weights']))
    print('frozen', chosen, 'eligible', eligible, flush=True)
    val, fog, rows = compare(net, 'val', names, ('submitted', chosen))
    baseline = json.loads((RUN / 'validation_native_261129.json').read_text())['methods']['coarse_ablation']['all']
    a, b = val['submitted'], val[chosen]
    if (any(baseline[k] != a[k] for k in ('TP','FP','FN','size_TP_FP_FN'))
            or abs(baseline['Q'] - a['Q']) > .0001):
        raise ValueError('Submitted model did not reproduce its reference validation results')
    with (RUN / 'water_zoom_frames_261129.csv').open('w', newline='') as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)
    ci = paired_ci(rows, ['submitted',chosen])
    decision = bool(eligible and improved(a, b))
    dest = RUN / 'water_zoom_validation_261129.json'
    write_json(dest, dict(frames=len(names), candidate=chosen, validation=val, fog=fog,
                          bootstrap=ci, supported=decision, baseline_submission=19573))
    print('finished', a['Q'], b['Q'], decision, flush=True)
    archive('waterzoomresult', f'冲前三局部放大实验：冻结 {chosen}；198 张验证 Q {a["Q"]:.2f} → {b["Q"]:.2f}，'
            f'漏检 {a["FN"]} → {b["FN"]}，误报 {a["FP"]} → {b["FP"]}。是否通过预定标准：{decision}')


if __name__ == '__main__':
    main()
