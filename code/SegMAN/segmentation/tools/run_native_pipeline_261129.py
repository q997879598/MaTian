"""Restartable AutoDL training, paired evaluation, photo gallery and blind export workflow."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import cv2
import torch

from archive_native_261129 import archive,preserve_weights
from export_resumable_261129 import export
from native_expert_261129 import RUN
from native_inference_261129 import NativeEnsemble
from train_maritime_261129 import china_time,write_json


def run(script,*options):
    print('start',china_time().isoformat(timespec='seconds'),script,*options,flush=True)
    subprocess.run([sys.executable,'-u','tools/'+script,*options],check=True)


def trainer_active():
    p=RUN/'pid_native_261129.txt'
    if not p.exists():return False
    proc=Path('/proc')/p.read_text().strip()/'cmdline'
    try:return b'tools/train_native_261129.py' in proc.read_bytes()
    except FileNotFoundError:return False


def make_report():
    decision=json.loads((RUN/'decision_native_261129.json').read_text())
    val=json.loads((RUN/'validation_native_261129.json').read_text())
    completion=json.loads((RUN/'training_done_261129.json').read_text())
    lines=['SegMAN 海事障碍物分割长训练实验','',
           f"共 {completion['steps']} 步，训练留出视频确定第 {completion['selected']} 步权重。融合系数 {decision['candidate_alpha']} 与原像素修正系数 {decision['refinement_strength']} 在另一组训练视频上选定。",
           '方法顺序涵盖上版锚点、固定相同融合系数但关闭原分辨率细化、完整融合、单独大模型。',
           '公开榜单第 20 条提交参考 Q 76.6，榜首 WaterFormer Q 84.0（2026-11-29 快照）。以下是本地验证结果，正式名次须新盲评。']
    for part,title in [('all','全部官方验证图'),('fog','真实雾子集')]:
        lines.extend(['',title,'方法 | Q | 水边界 μ | Pr | Re | F1 | mIoU | <=16px Re | <=16px F1 | TP | FP | FN'])
        for k,method in val['methods'].items():
            r=method[part];metrics=' | '.join(f'{r[n]:.2f}' for n in ('Q','WE_acc','Pr','Re','F1','mIoU','tiny_Re','tiny_F1'))
            lines.append(f"{k} | {metrics} | {r['TP']} | {r['FP']} | {r['FN']}")
    ci=val['paired_video_bootstrap']
    lines.extend(['',f"相对上版的 F1 差值，按 {ci['video_groups']} 个视频组进行 {ci['replicates']} 次配对重采样，95% 百分位区间 {ci['F1_delta_95pct']}。",
                  '选定实际使用版本：'+('原分辨率融合版' if decision['promote'] else '上版 SegMAN + DINOv2-B，保留新候选供对照'),
                  '照片质量核查采用 data/my_images 的原图、上版和新预测的同位置叠加及全尺寸掩膜。这些照片无人工真值，不能据此计算精度或证明航行安全。',
                  '同一权重开关高分辨率分支是推理消融；本次未把模型规模、采样和数据增广的贡献分别估计。',
                  '参考 WaterFormer 的大模型预训练和四类监督；参考 PointRend 的不确定区域与细节特征思想，本实现采用密集的原像素残差预测。'])
    benchmark=RUN/'benchmark_native_261129.json'
    if benchmark.exists():
        perf=json.loads(benchmark.read_text())
        lines.extend(['',f"相同 {perf['hardware']}、相同输入的同步计时（24 张、批量 1），全流程从内存 BGR 到类别图。"])
        for key in ('baseline','native_candidate'):
            r=perf[key];lines.append(f"{key} | {r['fps']:.2f} FPS | P95 {r['p95_ms']:.1f} ms | 显存峰值 {r['peak_allocated_MiB']:.0f} MiB")
    overlap=RUN/'myimages_training_overlap_261129.json'
    if overlap.exists():
        audit=json.loads(overlap.read_text())
        lines.append(f"个人图库 {audit['photos']} 张中有 {audit['possible_shared_composition']} 张与 MaSTr 训练参考场景匹配。7 组晴雾对均属于这个集合。外部实景定性图册另列未命中筛查的 13 张；这些图片没有真值。")
    for mode in ('anchor','native'):
        pairs=RUN/f'photo_pairs_{mode}_261129.json'
        if pairs.exists():
            qual=json.loads(pairs.read_text())
            if qual['aligned_pairs']:
                lines.append(f"{mode} | {qual['aligned_pairs']} 组对齐晴雾照片 | 像素一致率 {qual['overall_semantic_agreement']:.2f}% | 障碍物掩膜相互 IoU {qual['class_agreement_IoU'][0]:.2f}%")
    path=RUN/'长训练对照结果_261129.txt';tmp=path.with_suffix('.partial')
    tmp.write_text('\n'.join(lines)+'\n');os.replace(tmp,path)


def pipeline():
    while trainer_active() and not (RUN/'training_done_261129.json').exists():
        time.sleep(15)
    if not (RUN/'training_done_261129.json').exists():
        # Restarts after a power interruption use the last complete optimizer and EMA checkpoint.
        with (RUN/'training_261129.log').open('a') as log:
            proc=subprocess.Popen([sys.executable,'-u','tools/train_native_261129.py'],stdout=log,stderr=subprocess.STDOUT)
            (RUN/'pid_native_261129.txt').write_text(str(proc.pid))
            if proc.wait()!=0:raise RuntimeError('Resumed training failed: training_261129.log')
    preserve_weights()
    if not (RUN/'decision_native_261129.json').is_file():
        run('eval_native_261129.py')
    make_report()
    d=json.loads((RUN/'decision_native_261129.json').read_text())
    archive('evaluated','32,000 步训练与组间独立校准完成。长训练对照结果含新旧版、粗头消融、各尺寸、雾天和逐视频 F1 差的区间。验证变化 '+json.dumps(d['validation_gains'],ensure_ascii=False))
    if not (RUN/'myimages_native_261129.zip').is_file():
        run('preview_native_261129.py')
    if not (RUN/'photo_pairs_native_261129.json').is_file():
        run('paired_photos_261129.py','native')
    if not (RUN/'benchmark_native_261129.json').is_file():
        run('benchmark_native_261129.py')
    make_report()
    if d['promote']:
        cv2.setNumThreads(1);torch.set_num_threads(2)
        model=NativeEnsemble()
        spec=dict(method='native',alpha=d['recommended_alpha'],refinement_strength=d['refinement_strength'],weights=d['weights'],anchor=d['original_weight_hashes'])
        export(lambda image:model.predict(image,d['recommended_alpha'],d['refinement_strength']),RUN,spec,'LaRS_native_RGB')
    write_json(RUN/'complete_native_261129.json',dict(completed=china_time().isoformat(),promoted=d['promote'],
               gallery=str(RUN/'myimages_native_261129.zip'),blind_file=str(RUN/'LaRS_native_RGB_261129.zip') if d['promote'] else None,
               submitted=False))
    archive('complete','新一轮训练、验证、消融和实拍对照已经结束；若达到预定综合条件，已生成本轮候选的 1,203 张隐藏测试预测 ZIP。所有候选均未自动提交。')


if __name__=='__main__':
    with (RUN/'pipeline_261129.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:pipeline()
        except Exception as exc:
            archive('interrupted','流程中断，保留断点，详见 pipeline_261129.log 和 training_261129.log。'+str(exc))
            raise
