"""Version every experiment change and update the project conversation backup."""
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

base = Path(__file__).resolve().parents[1]
mem = base.parents[2]/'PROJECT_MEMORY'
run = base/'outputs/segman_review_261212'


def snapshot(note):
    today = datetime.now(timezone(timedelta(hours=8)))
    files = sorted((base/'tools').glob('*_261212.py'))
    for pattern in ('*.json','*.csv','*.npz','*.txt','review_ema_261212.pth'):
        files.extend(sorted(run.glob(pattern)))
    data = {str(p.relative_to(base)): p.read_bytes() for p in files}
    key = hashlib.sha256()
    for name, raw in data.items():
        key.update(name.encode())
        key.update(raw)
    version = key.hexdigest()[:16]
    dest = mem/'证据'/('single_review_'+version+'_261212.zip')
    if not dest.exists():
        tmp = dest.with_suffix('.partial')
        with ZipFile(tmp,'w',ZIP_DEFLATED) as z:
            for f,b in data.items():
                z.writestr(f,b)
        os.replace(tmp,dest)
    with ZipFile(dest) as z:
        assert all(z.read(f)==b for f,b in data.items())
    events = [
        dict(id='review261212.question',date='2026-12-12',kind='用户原文',text='现在你看看模型尚且还有哪些地方不足，尝试进一步优化'),
        dict(id='review261212.training',date='2026-12-12',kind='用户原文',text='我希望最终的成绩可以全面领先第二名，并且减少误报，你需要对模型进行进一步的保守优化，保留目前优势并且修复劣势，代码命名沿用日期格式，优化后进行训练，告诉我训练结束的时间，以及用最简要的语言描述你优化的内容'),
        dict(id='review261212.'+version,date=today.date().isoformat(),kind='交接更新',
             text=note+'。源码及结果归档在证据/'+dest.name)]
    subprocess.run([sys.executable,str(mem/'续写_20261128.py'),'--append'],
                   input=json.dumps(events,ensure_ascii=False),text=True,check=True)
    with ZipFile(mem/f'对话备份_{today:%Y%m%d}.zip') as z:
        assert z.read('证据/'+dest.name)==dest.read_bytes()
    print('verified backup',dest.name)


if __name__=='__main__':
    snapshot(sys.argv[1])
