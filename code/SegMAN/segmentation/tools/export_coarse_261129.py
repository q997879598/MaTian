"""Export the coarse-head LaRS test submission using the recorded validation settings."""
import json
from pathlib import Path

import cv2
import torch

from archive_native_261129 import archive, fingerprint
from export_resumable_261129 import export
from native_expert_261129 import RUN
from native_inference_261129 import NativeEnsemble
from train_maritime_261129 import write_json


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    decision = json.loads((RUN / 'decision_native_261129.json').read_text())
    validation = json.loads((RUN / 'validation_native_261129.json').read_text())
    training = json.loads((RUN / 'training_done_261129.json').read_text())
    score = validation['methods']['coarse_ablation']['all']['Q']
    alpha = validation['alpha']
    if alpha != 0.35 or int(training['selected']) != 16000 or round(score, 2) != 87.08:
        raise ValueError('Checkpoint or fusion settings differ from the requested validation run')
    hashes = {**decision['weights'], **decision['original_weight_hashes']}
    for name, expected in hashes.items():
        if fingerprint(Path(name)) != expected:
            raise ValueError(f'Weight checksum mismatch: {name}')
    spec = dict(variant='coarse_ablation', checkpoint_step=16000, weights=hashes,
                validation_Q=score, alpha=alpha, coarse=True, refinement_strength=0.0)
    model = NativeEnsemble()

    def predict(image):
        return model.mask(model.evidence(image), alpha, coarse=True, strength=0.0)

    out = RUN / 'blind_coarse_261129'
    path = export(predict, out, spec, 'LaRS_Q87_08_coarse')
    result = json.loads((out / 'test_manifest_261129.json').read_text())
    write_json(RUN / 'coarse_blind_manifest_261129.json', {**result, 'path': str(path)})
    archive('coarseblindready', f'已核验 Q 87.08 粗分支的 {result["files"]} 张 LaRS 隐藏测试预测，'
            f'提交包 {path}，SHA-256 {result["sha256"]}。尚未提交排行榜')


if __name__ == '__main__':
    main()
