"""Snapshot each deployed source revision and the latest experiment results in PROJECT_MEMORY."""
from datetime import datetime, timezone, timedelta
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import zipfile

ROOT = Path('/root/autodl-tmp/MaTian/PROJECT_MEMORY')
SEG = Path(__file__).resolve().parents[1]
OUT = SEG/'outputs/segman_dino_recall_261129'


def backup(stage, note):
    date = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d')
    sources = sorted((SEG/'tools').glob('*_261129.py'))
    extra = [p for p in sorted(OUT.glob('*_261129.json')) if p.name not in {'progress_261129.json'}]
    extra += sorted(OUT.glob('*_261129.md'))
    files = sources + extra
    digest = hashlib.sha256()
    for p in files:
        digest.update(str(p.relative_to(SEG)).encode())
        digest.update(p.read_bytes())
    revision = digest.hexdigest()[:12]
    name = f'SegMAN_261129_{stage}_{revision}_261129.zip'
    with (OUT/'backup_261129.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        dest = ROOT/'证据'/name
        if not dest.exists():
            tmp = dest.with_suffix('.partial')
            with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
                for p in files:
                    z.write(p,str(p.relative_to(SEG)))
            tmp.replace(dest)
        with zipfile.ZipFile(dest) as z:
            assert z.testzip() is None and all(z.read(str(p.relative_to(SEG))) == p.read_bytes() for p in files)
        item = dict(id=f'15.{stage}.{revision}',date=f'{date[:4]}-{date[4:6]}-{date[6:]}',
                    kind='交接更新',text=note+'。归档文件：证据/'+name)
        subprocess.run([sys.executable,str(ROOT/'续写_20261128.py'),'--append'],
                       input=json.dumps([item],ensure_ascii=False),text=True,check=True,capture_output=True)
        with zipfile.ZipFile(ROOT/f'对话备份_{date}.zip') as z:
            assert z.testzip() is None and z.read('证据/'+name)==dest.read_bytes()
        print('backup verified',name,len(sources),'scripts',flush=True)


if __name__ == '__main__':
    backup(sys.argv[1],sys.argv[2])
