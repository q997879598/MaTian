"""Compare locked settings across trained models, export one selected checkpoint, then audit errors."""
import json
import subprocess
import sys
import time
from pathlib import Path

from train_scale_refine_20261127 import atomic_json

OUT=Path('outputs/segman_b_resume_20261128')
SCALE=Path('outputs/segman_b_scale_refine_20261127')
APP=Path('outputs/segman_b_appearance_refine_20261127')
CTX=Path('outputs/segman_b_context_refine_20261128')


def read(path):
    return json.loads(path.read_text())


def main():
    while not (CTX/'validation_20261128.json').is_file() or not (OUT/'run_summary_20261128.json').is_file():
        time.sleep(8)
    previous=read(OUT/'run_summary_20261128.json')
    scale=read(SCALE/'calibration_20261127.json')
    app=read(APP/'appearance_calibration_20261127.json')
    context=read(CTX/'calibration_20261128.json')
    validation=[SCALE/'validation_20261127.json',APP/'validation_20261127.json',CTX/'validation_20261128.json']
    for p in validation:
        r=read(p)
        assert (r['frames'],r['fog_frames'])==(198,12)
    w=previous['selected']
    early=app['results'][app['choice']]['selection_score']
    candidate=context['results'][context['choice']]['selection_score']
    if candidate>early:
        winner='context_refine'
        directory=CTX
        config='local_configs/segman/base/segman_b_context_refine_20261128.py'
        checkpoint=CTX/'best_context_refine_20261128.pth'
    else:
        winner=w
        directory=APP if w=='appearance_refine' else SCALE
        config=previous['config']
        checkpoint=Path(previous['checkpoint'])
    print('Selected on 225 training-calibration images:',winner,'scores',early,candidate,flush=True)
    for directory_to_audit,label in [(SCALE,'scale'),(APP,'appearance'),(CTX,'context')]:
        subprocess.run([sys.executable,'tools/audit_obstacles_20261128.py','--new-dir',str(directory_to_audit),
            '--out',str(OUT/(label+'_error_audit_20261128.json'))],check=True)
    result=dict(selected=winner,config=config,checkpoint=str(checkpoint),
                scores=dict(scale=scale['results'][scale['choice']]['selection_score'],
                            appearance=early,context=candidate),
                choices=dict(scale=scale['choice'],appearance=app['choice'],context=context['choice']),
                models={k:read(p) for k,p in zip(['scale','appearance','context'],validation)},
                export_dir=str(directory),protocol='training-only calibration score: 0.75 Q + 0.15 fog_F1 + 0.10 WE_acc')
    atomic_json(OUT/'final_selection_20261128.json',result)
    manifest=directory/'test_manifest_20261128.json'
    if not manifest.exists():
        subprocess.run([sys.executable,'-u','tools/export_lars_test_20261128.py','--config',config,
                        '--checkpoint',str(checkpoint),'--out-dir',str(directory)],check=True)
    result['archive']=read(manifest)
    assert result['archive']['files']==1203 and result['archive']['checkpoint']==str(checkpoint)
    atomic_json(OUT/'final_results_20261128.json',result)
    print('FINAL COMPLETE',winner,result['archive']['sha256'],flush=True)


if __name__=='__main__':
    main()
