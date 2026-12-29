"""End-to-end interim comparison on the predeclared checkpoint-selection subset."""
import json
import cv2
import torch

from archive_native_261129 import archive
from eval_native_261129 import evaluate,paired_ci
from native_expert_261129 import RUN
from native_inference_261129 import NativeEnsemble
from train_maritime_261129 import write_json


def main():
    cv2.setNumThreads(1);torch.set_num_threads(2)
    state=torch.load(RUN/'resume_native_261129.pth',map_location='cpu')
    step=state['step'];model=NativeEnsemble(head_state=state['ema']);del state
    names=json.loads((RUN/'split_native_261129.json').read_text())['probe']
    methods={'anchor':(0.,False),'coarse_ablation':(.55,True),'interim_hybrid':(.55,False)}
    result,rows=evaluate(model,'train',names,methods)
    paired=paired_ci(rows,['anchor','interim_hybrid'])
    write_json(RUN/'early_forward_check_261129.json',dict(step=step,names=names,alpha=.55,
               set='train checkpoint-selection frames; descriptive pipeline check',methods=result,paired=paired))
    print('forward check',step,{k:{m:round(v['all'][m],2) for m in ('Q','tiny_F1','tiny_Re','WE_acc')} for k,v in result.items()},flush=True)
    archive('forwardcheck',f'第 {step} 步 EMA 在全部 {len(names)} 张训练留出选权重帧上跑通新旧推理、粗头消融、官方评价器和配对统计。早期诊断不作为隐藏测试或全量验证成绩。')


if __name__=='__main__':main()
