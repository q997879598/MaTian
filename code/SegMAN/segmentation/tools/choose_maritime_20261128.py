"""Validate all candidates, preserve the train-calibrated choice and export the best validation-Q model."""
import json
import subprocess
import sys
import time
from pathlib import Path

from finish_maritime_20261128 import OUT, SCALE, APP, CTX, read
from train_scale_refine_20261127 import atomic_json

PIX=Path('outputs/segman_b_pixel_maritime_20261128')


def run(tool,*args):
    subprocess.run([sys.executable,'-u','tools/'+tool,*map(str,args)],check=True)


def main():
    while not (CTX/'validation_20261128.json').is_file() or not (OUT/'run_summary_20261128.json').is_file():
        time.sleep(8)
    if not (PIX/'replay_20261128.json').is_file():
        run('eval_pixel_maritime_20261128.py')
    cases={'scale':(SCALE,'20261127','scale_refine'),'appearance':(APP,'20261127','appearance_refine'),
           'context':(CTX,'20261128','context_refine'),'pixel':(PIX,'20261128','pixel_maritime')}
    metrics={k:read(d/('validation_'+date+'.json')) for k,(d,date,_) in cases.items()}
    assert all((v['frames'],v['fog_frames'])==(198,12) for v in metrics.values())
    previous=read(OUT/'run_summary_20261128.json')
    scale=read(SCALE/'calibration_20261127.json')
    app=read(APP/'appearance_calibration_20261127.json')
    context=read(CTX/'calibration_20261128.json')
    scores={'scale':scale['results'][scale['choice']]['selection_score'],
            'appearance':app['results'][app['choice']]['selection_score'],
            'context':context['results'][context['choice']]['selection_score'],
            'pixel':scale['results']['pixel']['selection_score']}
    train_choice=previous['selected'].replace('_refine','')
    if scores['context']>scores[train_choice]:train_choice='context'
    val_choice=max(metrics,key=lambda k:(metrics[k]['all']['Q'],metrics[k]['fog']['F1']))
    for k,(dir_,_,_) in cases.items():
        run('audit_obstacles_20261128.py','--new-dir',dir_,'--out',OUT/(k+'_error_audit_20261128.json'))
    directory,date,stem=cases[val_choice]
    config='local_configs/segman/base/segman_b_'+stem+'_'+date+'.py'
    weights=directory/('best_'+stem+'_'+date+'.pth')
    assert weights.is_file()
    result=dict(selected_by_validation=val_choice,selected_by_train_calibration=train_choice,
                scores=scores,choices=dict(scale=scale['choice'],appearance=app['choice'],context=context['choice']),
                checkpoint=str(weights),config=config,models=metrics,export_dir=str(directory))
    atomic_json(OUT/'final_selection_20261128.json',result)
    print('selection: validation Q',val_choice,'training calibration',train_choice,flush=True)
    manifest=directory/'test_manifest_20261128.json'
    if not manifest.is_file():
        run('export_lars_test_20261128.py','--config',config,'--checkpoint',weights,'--out-dir',directory)
    result['archive']=read(manifest)
    assert result['archive']['files']==1203 and result['archive']['checkpoint']==str(weights)
    atomic_json(OUT/'final_results_20261128.json',result)
    print('FINAL COMPLETE',val_choice,result['archive']['sha256'],flush=True)


if __name__=='__main__':
    main()
