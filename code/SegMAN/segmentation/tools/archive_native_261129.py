"""Back up this dated experiment with versioned sources, status and recoverable trained weights."""
from datetime import datetime,timedelta,timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZIP_DEFLATED,ZipFile

SEG=Path(__file__).resolve().parents[1]
RUN=SEG/'outputs/segman_native_detail_261129'
OLD=SEG/'outputs/segman_dino_recall_261129'
MEM=Path('/root/autodl-tmp/MaTian/PROJECT_MEMORY')


def fingerprint(path):
    sha=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):sha.update(block)
    return sha.hexdigest()


def archive(stage,note):
    now=datetime.now(timezone(timedelta(hours=8)))
    with (RUN/'archive_native_261129.lock').open('a') as locking:
        fcntl.flock(locking,fcntl.LOCK_EX)
        files=sorted((SEG/'tools').glob('*_261129.py'))+sorted(RUN.glob('*_261129.json'))+sorted(RUN.glob('*_261129.txt'))
        files+=sorted(RUN.glob('*.sha256'))
        # Read each small artifact once to keep snapshots consistent during concurrent progress writes.
        content={f.relative_to(SEG).as_posix():f.read_bytes() for f in files}
        if (RUN/'training_261129.log').exists():
            content['training_tail_261129.txt']=(RUN/'training_261129.log').read_bytes()[-32000:]
        sha=hashlib.sha256()
        for key,value in content.items():sha.update(key.encode());sha.update(value)
        version=sha.hexdigest()[:12]
        dest=MEM/'证据'/f'原分辨率海事分割_{stage}_{version}_261129.zip'
        if not dest.exists():
            tmp=dest.with_suffix('.partial')
            with ZipFile(tmp,'w',ZIP_DEFLATED) as z:
                for key,value in content.items():z.writestr(key,value)
            os.replace(tmp,dest)
        with ZipFile(dest) as z:
            assert z.testzip() is None and all(z.read(k)==v for k,v in content.items())
        entry=dict(id=f'17.{stage}.{version}',date=now.date().isoformat(),kind='交接更新',text=note+'。源码与结果包：证据/'+dest.name)
        subprocess.run([sys.executable,str(MEM/'续写_20261128.py'),'--append'],input=json.dumps([entry],ensure_ascii=False),
                       text=True,check=True,capture_output=True)
        with ZipFile(MEM/f'对话备份_{now:%Y%m%d}.zip') as z:
            assert z.testzip() is None and z.read('证据/'+dest.name)==dest.read_bytes()
        print('archive verified',dest.name,flush=True)


def preserve_weights():
    folder=MEM/'模型快照_261129';folder.mkdir(exist_ok=True)
    old=json.loads((OLD/'decision_261129.json').read_text())['weights']
    jobs=[(SEG/p,h) for p,h in old.items()]
    for name in ('dinov2_vitl14_261129.pth','best_native_261129.pth'):
        src=RUN/name
        if src.exists():jobs.append((src,fingerprint(src)))
    table={}
    for src,h in jobs:
        # Immutable names keep the existing best snapshot when later probes select another head.
        dest=folder/(src.stem+'_'+h[:12]+'_261129.pth')
        if not dest.is_file():
            tmp=dest.with_suffix('.partial')
            shutil.copyfile(src,tmp)
            if fingerprint(tmp)!=h:raise IOError(src)
            os.replace(tmp,dest)
        if fingerprint(dest)!=h:raise IOError(dest)
        table[str(src.relative_to(SEG))]=dict(path=str(dest),sha256=h)
    tmp=RUN/'weights_snapshot_261129.partial'
    tmp.write_text(json.dumps(table,ensure_ascii=False,indent=2))
    os.replace(tmp,RUN/'weights_snapshot_261129.json')
    print('saved',len(table),'verified weight files',flush=True)


if __name__=='__main__':
    if sys.argv[1]=='weights':preserve_weights()
    else:archive(sys.argv[1],sys.argv[2])
