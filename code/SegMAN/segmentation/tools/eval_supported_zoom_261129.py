"""Fit the component acceptance policy on the same training-only calibration split."""
import csv
import json
from pathlib import Path

import cv2
import torch

from archive_native_261129 import archive, fingerprint
from dino_maritime_261129 import ROOT
from eval_native_261129 import paired_ci
from eval_water_zoom_261129 import compare, improved
from maritime_data_261129 import group
from native_expert_261129 import RUN
from supported_zoom_261129 import SupportedZoom
from train_maritime_261129 import write_json


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    split = json.loads((RUN / 'split_native_261129.json').read_text())
    if set(map(group, split['fusion'])) & set(map(group, split['fit'] + split['probe'])):
        raise ValueError('Calibration group overlap')
    manifest = json.loads((RUN / 'coarse_blind_manifest_261129.json').read_text())
    for path, expected in manifest['model']['weights'].items():
        if fingerprint(Path(path)) != expected:
            raise ValueError(path)
    net = SupportedZoom()
    settings = ('submitted', 'growth35', 'growth60', 'confirmed35', 'confirmed60')
    cal, _, _ = compare(net, 'train', split['fusion'], settings)
    eligible = [k for k in settings[1:] if improved(cal['submitted'],cal[k])]
    chosen = max(eligible or settings[1:], key=lambda k:cal[k]['Q'])
    write_json(RUN / 'supported_zoom_calibration_261129.json',
               dict(chosen=chosen, eligible=eligible, scores=cal, frames=len(split['fusion']),
                    weights=manifest['model']['weights']))
    print('frozen', chosen, 'eligible', eligible, flush=True)
    names = (ROOT / 'val/image_list.txt').read_text().splitlines()
    assert len(names) == len(set(names)) == 198
    val, fog, rows = compare(net, 'val', names, ('submitted', chosen))
    baseline = json.loads((RUN / 'validation_native_261129.json').read_text())['methods']['coarse_ablation']['all']
    a, b = val['submitted'], val[chosen]
    if any(baseline[k] != a[k] for k in ('TP','FP','FN','size_TP_FP_FN')) or abs(a['Q']-baseline['Q']) > .0001:
        raise ValueError('Submitted model replay failed')
    ci = paired_ci(rows, ['submitted', chosen])
    with (RUN / 'supported_zoom_frames_261129.csv').open('w', newline='') as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)
    decision = bool(eligible and improved(a, b))
    write_json(RUN / 'supported_zoom_validation_261129.json',
               dict(candidate=chosen, frames=len(names), validation=val, fog=fog, bootstrap=ci,
                    supported=decision, baseline_submission=19573))
    print('finished', a['Q'], b['Q'], decision, flush=True)
    archive('supportedzoomresult', f'局部放大空间筛选对照完成，冻结 {chosen}，验证 Q {a["Q"]:.2f} → {b["Q"]:.2f}，'
            f'漏检 {a["FN"]} → {b["FN"]}，误报 {a["FP"]} → {b["FP"]}，通过预设标准 {decision}')


if __name__ == '__main__':
    main()
