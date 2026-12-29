"""Compare end-to-end single-image prediction latency on the same in-memory validation frames."""
import gc
import json
import time
import cv2
import numpy as np
import torch

from dino_maritime_261129 import ROOT
from maritime_data_261129 import stable
from native_expert_261129 import RUN
from native_inference_261129 import NativeEnsemble
from predict_maritime_261129 import MaritimeInference
from preview_native_261129 import anchor_predict
from train_maritime_261129 import write_json


def measured(predict,images):
    for image in images[:5]:predict(image)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    samples=[]
    for image in images[5:]:
        torch.cuda.synchronize();t=time.perf_counter()
        predict(image)
        torch.cuda.synchronize();samples.append(time.perf_counter()-t)
    return dict(batch=1,warmup=5,timed_frames=len(samples),fps=len(samples)/sum(samples),
                median_ms=1000*float(np.median(samples)),p95_ms=1000*float(np.percentile(samples,95)),
                peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20)


def main():
    cv2.setNumThreads(1);torch.set_num_threads(2)
    ids=sorted((ROOT/'val/image_list.txt').read_text().splitlines(),key=stable)[:29]
    images=[cv2.imread(str(ROOT/'val/images'/(n+'.jpg'))) for n in ids]
    old=MaritimeInference();anchor=measured(lambda rgb:anchor_predict(old,rgb),images)
    del old;gc.collect();torch.cuda.empty_cache()
    net=NativeEnsemble();choice=json.loads((RUN/'decision_native_261129.json').read_text())
    new=measured(lambda rgb:net.predict(rgb,choice['candidate_alpha'],choice['refinement_strength']),images)
    data=dict(hardware=torch.cuda.get_device_name(),timing='decoded BGR in memory to CPU class map, native test implementation',
              image_ids=ids,baseline=anchor,native_candidate=new,
              native_head_trainable_parameters=sum(p.numel() for p in net.large.head.parameters()))
    write_json(RUN/'benchmark_native_261129.json',data)
    print('matched inference benchmark',data['hardware'],anchor,new,flush=True)


if __name__=='__main__':main()
