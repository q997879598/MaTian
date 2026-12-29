"""Resume the November 27 LaRS experiments and export the training-selected model.

Run from the SegMAN segmentation directory with the project's segman interpreter.
Existing outputs are reused and already running jobs are allowed to finish.
"""
import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

SCALE = Path('outputs/segman_b_scale_refine_20261127')
APPEARANCE = Path('outputs/segman_b_appearance_refine_20261127')
RECOVERY = Path('outputs/segman_b_resume_20261128')
FIT = 'tools/train_scale_refine_20261127.py'
ABLATE = 'tools/ablate_scale_refine_20261128.py'
VISUAL = 'tools/train_appearance_refine_20261128.py'
PREDICT = 'tools/export_lars_test_20261127.py'


def read(path):
    return json.loads(path.read_text())


def ready(path):
    return path.is_file() and bool(read(path))


def live_workers(script):
    """Match other training jobs in this checkout by their script argument."""
    proc = Path('/proc')
    names = []
    for path in proc.glob('[0-9]*/cmdline'):
        try:
            args = path.read_bytes().rstrip(b'\0').split(b'\0')
            pid = int(path.parent.name)
            if pid == os.getpid() or not args or Path(os.fsdecode(args[0])).name.split('.')[0] not in ('python','python3'):
                continue
            if (path.parent / 'cwd').resolve() != Path.cwd() or b'-c' in args:
                continue
            if any(os.fsdecode(a) in (script, str(Path(script).resolve())) for a in args[1:]):
                names.append(pid)
        except (OSError, ValueError):
            continue
    return names


def run(script, args, logfile):
    env = dict(os.environ, MPLBACKEND='Agg', PYTHONPATH=str(Path.cwd()),
               PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2')
    print('Executing',script,*args,flush=True)
    with logfile.open('a') as out:
        subprocess.run([sys.executable,'-u',script,*map(str,args)],env=env,
                       stdout=out,stderr=subprocess.STDOUT,check=True)


def complete(script, args, marker, logfile):
    if ready(marker):
        return
    # The November 27 ablation launcher polls for the validation result before
    # spawning the scoring worker. Give its polling loop time to hand off.
    if script == ABLATE:
        time.sleep(7)
    seen = set()
    while not ready(marker):
        pids = live_workers(script)
        if not pids:
            break
        if set(pids) != seen:
            print('Continuing existing worker',script,pids,flush=True)
            seen = set(pids)
        time.sleep(12)
    if not ready(marker):
        run(script,args,logfile)
    if not ready(marker):
        raise RuntimeError(f'{script} exited without writing {marker}')


def cache_ready():
    path = SCALE/'split_20261127.json'
    if not path.exists():
        return False
    groups = read(path)
    cache = SCALE/'cache_20261127'
    return all((cache/(name+'_20261127.npz')).is_file()
               for subset in ('fit','calibration') for name in groups[subset])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--export',action='store_true',
                    help='Generate official-format test predictions after validating the selected model.')
    args = ap.parse_args()
    if not Path(FIT).is_file():
        ap.error('Run from the SegMAN segmentation directory containing the dated training scripts.')
    RECOVERY.mkdir(parents=True,exist_ok=True)
    lock = (RECOVERY/'run_20261128.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    scale_val = SCALE/'validation_20261127.json'
    app_val = APPEARANCE/'validation_20261127.json'
    # Both stages still need the cache if their fitted weights have not been saved.
    if not ((SCALE/'best_scale_refine_20261127.pth').is_file()
            and (APPEARANCE/'best_appearance_refine_20261127.pth').is_file()):
        cache_script = 'tools/cache_evidence_20261127.py'
        while not cache_ready() and live_workers(cache_script):
            time.sleep(12)
        if not cache_ready():
            run(cache_script,['--cache',SCALE/'cache_20261127'],RECOVERY/'cache_20261128.log')
        if not cache_ready():
            raise RuntimeError('Training evidence is incomplete')
    complete(FIT,[],scale_val,RECOVERY/'scale_20261128.log')
    complete(ABLATE,[],SCALE/'ablations_20261128.json',RECOVERY/'ablation_20261128.log')
    complete(VISUAL,[],app_val,RECOVERY/'appearance_20261128.log')
    scale_cal = read(SCALE/'calibration_20261127.json')
    app_cal = read(APPEARANCE/'appearance_calibration_20261127.json')
    base_score = app_cal['results']['base']['selection_score']
    candidate = app_cal['choice']
    score = app_cal['results'][candidate]['selection_score']
    use_appearance = candidate != 'base' and score > base_score+1e-8
    target = APPEARANCE if use_appearance else SCALE
    stem = 'appearance_refine' if use_appearance else 'scale_refine'
    weights = target/('best_'+stem+'_20261127.pth')
    config = 'local_configs/segman/base/segman_b_'+stem+'_20261127.py'
    result = dict(selected=stem, scale_preset=scale_cal['choice'], visual_preset=candidate,
                  selection_scores=dict(scale=base_score,appearance=score),
                  checkpoint=str(weights), config=config, scale_validation=read(scale_val),
                  appearance_validation=read(app_val))
    if args.export:
        manifest = target/'test_manifest_20261127.json'
        complete(PREDICT,['--checkpoint',weights,'--config',config,'--out-dir',target],
                 manifest,RECOVERY/'export_20261128.log')
        result['export'] = read(manifest)
    dest = RECOVERY/'run_summary_20261128.json'
    temp = RECOVERY/'run_summary_partial_20261128.json'
    temp.write_text(json.dumps(result,indent=2))
    os.replace(temp,dest)
    print('Selected',stem,'and wrote',dest,flush=True)


if __name__=='__main__':
    main()
