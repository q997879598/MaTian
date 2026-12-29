"""在 AutoDL 项目记忆目录中按日追加对话，生成可离线打开的 UTF-8 文本和 ZIP。"""
import argparse
from datetime import date, datetime, timedelta, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parent
KINDS = {'用户原文','助手原文','助手进度','助手摘要','交接更新'}
CREDENTIALS = [
    (r'(?i)([?&](?:token|access_token|api_key|password|signature|sig)=)[^\s&<>\\)\]]+', r'\1[已移除]'),
    (r'(?i)jupyter-autodl-container-[A-Za-z0-9_-]+', '[已移除登录令牌]'),
    (r'(?i)(\bauthorization\s*:\s*(?:token|bearer)\s+)[^\s]+', r'\1[已移除]'),
]


def clean(text):
    for pattern, replacement in CREDENTIALS:
        text = re.sub(pattern,replacement,text)
    return text


def records(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def write_atomic(path, data):
    with NamedTemporaryFile(dir=ROOT,delete=False) as f:
        temp=Path(f.name)
        try:
            f.write(data.encode('utf-8'));f.flush();os.fsync(f.fileno())
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    try:
        os.replace(temp,path)
    finally:
        temp.unlink(missing_ok=True)


def normalize(entry):
    if not isinstance(entry,dict):
        raise ValueError('每条消息应为一个 JSON 对象。')
    key=entry['id']; day=entry['date']; kind=entry['kind']; body=entry['text']
    if not re.fullmatch(r'[A-Za-z0-9_.-]{1,100}',key) or kind not in KINDS:
        raise ValueError('id 或 kind 无效。')
    if date.fromisoformat(day).isoformat()!=day or not isinstance(body,str) or not body.strip():
        raise ValueError('日期格式应为 YYYY-MM-DD，且 text 不能为空。')
    return dict(id=key,date=day,kind=kind,text=clean(body.strip()))


def render(row):
    return f"【{row['date']}　{row['kind']}　{row['id']}】\n{row['text']}\n"


def publish(day):
    paths=sorted(ROOT.glob('对话_????????.jsonl'))
    states=[]
    for path in paths:
        events=records(path)
        write_atomic(path.with_suffix('.txt'),'\n'.join(render(r) for r in events))
        states.extend(r for r in events if r['kind']=='交接更新')
    state_file=ROOT/f'项目进展_{day}.txt'
    write_atomic(state_file,'毕业设计项目交接｜最近更新在上\n\n'+'\n'.join(render(r) for r in reversed(states)))
    files=[*paths,*(p.with_suffix('.txt') for p in paths),state_file,
           *sorted(ROOT.glob('先读我_*.txt')),Path(__file__).resolve(),
           *sorted(f for f in (ROOT/'证据').glob('*') if f.is_file())]
    target=ROOT/f'对话备份_{day}.zip'
    with NamedTemporaryFile(dir=ROOT,delete=False) as f:temp=Path(f.name)
    try:
        with ZipFile(temp,'w',ZIP_DEFLATED) as z:
            for p in files:z.write(p,p.relative_to(ROOT).as_posix())
        with ZipFile(temp) as z:
            if z.testzip() is not None:raise OSError('ZIP 校验失败。')
        os.replace(temp,target)
    finally:
        temp.unlink(missing_ok=True)
    print(f'{target.name}，{len(files)} 个文件，SHA-256 {hashlib.sha256(target.read_bytes()).hexdigest()}')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--append',action='store_true',help='从标准输入读取一个 JSON 对象或数组。省略时只重建备份。')
    args=parser.parse_args()
    entries=[]
    if args.append:
        payload=json.load(sys.stdin)
        entries=[normalize(r) for r in (payload if isinstance(payload,list) else [payload])]
    day=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d')
    with (ROOT/'归档_20261128.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        files=sorted(ROOT.glob('对话_????????.jsonl'))
        seen={r['id']:r for f in files for r in records(f)}
        additions={}
        for row in entries:
            prev=seen.get(row['id'])
            if prev is not None and prev!=row:
                raise ValueError('同一 id 已有不同内容；更正请另加一条消息。')
            if prev is None:
                seen[row['id']]=row
                additions.setdefault(row['date'].replace('-',''),[]).append(row)
        for d,rows in additions.items():
            f=ROOT/f'对话_{d}.jsonl'
            all_rows=(records(f) if f.exists() else [])+rows
            write_atomic(f,''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in all_rows))
        publish(day)


if __name__=='__main__':main()
