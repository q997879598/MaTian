"""Evaluate full and fog-only LaRS validation predictions using the official toolkit."""
import argparse
import json
from pathlib import Path
import sys
import cv2

if __name__ == '__main__':
    ap=argparse.ArgumentParser()
    for key in ['repo','val','predictions','out']: ap.add_argument('--'+key,type=Path,required=True)
    ap.add_argument('method')
    args=ap.parse_args()
    sys.path.insert(0,str(args.repo.resolve()))
    from lars_eval.config import get_cfg
    from lars_eval import SemanticEvaluator
    cv2.setNumThreads(1)
    available=(args.val/'image_list.txt').read_text().splitlines()
    flags=json.loads((args.val/'image_annotations.json').read_text())['annotations']
    fog={Path(row['file_name']).stem for row in flags if row['labels']['special']['fog']}
    files={p.stem for p in (args.predictions/args.method).glob('*.png')}
    if files != set(available):raise ValueError('Incomplete validation predictions')
    for part in ['all','fog']:
        cfg=get_cfg(str(args.repo/'configs/v1.0.0/lars_val_semantic_lbl.yaml')).clone()
        cfg.defrost()
        cfg.PATHS.DATASET_ROOT=str(args.val.resolve())
        cfg.freeze()
        evaluator=SemanticEvaluator(cfg)
        if part=='fog':
            evaluator.image_list=[n for n in evaluator.image_list if n in fog]
        result=evaluator.evaluate(str(args.predictions/args.method),str(args.out/args.method/part),args.method)
        print(part,len(evaluator.image_list),result,flush=True)

