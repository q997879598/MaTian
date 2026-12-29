"""Append-only project record and verified, versioned code snapshot. No connection details."""
from pathlib import Path
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from zipfile import ZIP_DEFLATED,ZipFile

BASE=Path(__file__).resolve().parents[1]
MEM=BASE.parents[2]/'PROJECT_MEMORY'
RUN=BASE/'outputs/segman_shore_guard_261222'
SOURCES=['shore_guard_261222.py','eval_guard_261222.py','train_guard_261222.py',
         'check_guard_261222.py','archive_guard_261222.py','岸线复核说明_261222.md']


def bundle():
    paths=[BASE/'tools'/n for n in SOURCES]
    for pattern in ('*_261222.json','*_261222.csv','guard_ema_261222.pth','resume_261222.pth'):
        paths.extend(sorted(RUN.glob(pattern)))
    data={str(p.relative_to(BASE)):p.read_bytes() for p in paths}
    checked={k:hashlib.sha256(v).hexdigest() for k,v in data.items()}
    data['SHA256_261222.json']=json.dumps(checked,sort_keys=True,indent=2,ensure_ascii=False).encode()
    return data


def snapshot(stage,note):
    if stage not in ('prepared','trained','evaluated'):
        raise ValueError(stage)
    day=datetime.now(timezone(timedelta(hours=8))).date()
    with (MEM/'归档岸线_261222.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        data=bundle()
        digest=hashlib.sha256(data['SHA256_261222.json']).hexdigest()[:16]
        fp=MEM/'证据'/f'shore_guard_{stage}_{digest}_261222.zip'
        if not fp.exists():
            with tempfile.NamedTemporaryFile(dir=MEM,delete=False) as t:
                temp=Path(t.name)
            try:
                with ZipFile(temp,'w',ZIP_DEFLATED) as z:
                    for k,v in data.items():
                        z.writestr(k,v)
                os.replace(temp,fp)
            finally:
                temp.unlink(missing_ok=True)
        with ZipFile(fp) as z:
            if z.testzip() or not all(z.read(k)==v for k,v in data.items()):
                raise RuntimeError('Inner archive incomplete')
        events=[
          dict(id='shore261222.status',date='2026-12-22',kind='用户原文',text='查看训练成果，目前是无卡模式'),
          dict(id='shore261222.assess',date='2026-12-22',kind='用户原文',text='目前说明现在的模型优化是失败的吗'),
          dict(id='shore261222.failed',date='2026-12-22',kind='助手摘要',
               text='已核对 261212 训练完成 10062 步。验证 Q 88.641→87.968，FP 149→166，FN 74→75，水边界 78.18→78.77。保留 #19580，未提交新结果。'),
          dict(id='shore261222.request',date='2026-12-22',kind='用户原文',
               text='那你就以目前成绩最好的模型为基础，结合这次优化失败的原因，参考主流论文进一步改进模型，尽量减少误报并且保留目前的优势。现在是无卡模式，你先把代码改好，依旧用日期后缀并同步备份，等我有卡了再训练'),
          dict(id=f'shore261222.{day:%Y%m%d}.{stage}.{digest}',date=day.isoformat(),kind='交接更新',
               text=note+' 代码与证据包在 证据/'+fp.name+'。')
        ]
        subprocess.run([sys.executable,str(MEM/'续写_20261128.py'),'--append'],text=True,
                       input=json.dumps(events,ensure_ascii=False),check=True)
        outer=MEM/f'对话备份_{day:%Y%m%d}.zip'
        with ZipFile(outer) as z:
            if z.testzip() or z.read('证据/'+fp.name)!=fp.read_bytes():
                raise RuntimeError('Outer backup incomplete')
            if events[-1]['id'] not in z.read(f'项目进展_{day:%Y%m%d}.txt').decode():
                raise RuntimeError('Missing project state')
        print('verified',fp.name,outer.name,flush=True)


if __name__=='__main__':
    if (RUN/'decision_261222.json').exists():
        res=json.loads((RUN/'decision_261222.json').read_text())
        snapshot('evaluated','复核实验已验证，推荐 '+res['recommended']+'。详情见 decision_261222.json。')
    elif (RUN/'train_done_261222.json').exists():
        snapshot('trained','岸线复核头已完成训练，尚待校准与验证。')
    elif (RUN/'progress_261222.json').exists():
        snapshot('prepared','已开始复核实验，最终结果尚待核实，见 progress_261222.json。')
    else:
        snapshot('prepared','基于 #19580 冻结模型，增加大块障碍物水侧边缘复核头。保护独立小目标、实例邻域和放大补检部分，禁止新增障碍物，切断时回退。新划分为 2276 张训练、63 张校准、198 张验证。CPU 统计显示 149 个误报中有 120 个连接大块障碍物。固定规则对照 FP 149→148、FN 74→75，不采用。已做 CPU 前向和回放，复核头未训练，未替换原模型，未提交。等用户确认有卡后，在 segmentation 运行 tools/train_guard_261222.py --train，先看 tools/岸线复核说明_261222.md。')
