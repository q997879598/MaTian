"""Archive System1228 in the existing dated PROJECT_MEMORY structure."""
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZipFile, ZIP_DEFLATED

HERE = Path(__file__).resolve().parent
MEM = HERE.parents[1] / 'PROJECT_MEMORY'
FILES = ('view_261228.html','ui_261228.css','app_261228.js','geometry_261228.js',
         'build_261228.py','serve_261228.py','check_261228.py','test_261228.js',
         'archive_261228.py','README_261228.md','System1228_261228.html')
sha=lambda b:hashlib.sha256(b).hexdigest()

def archive():
    day=datetime.now(timezone(timedelta(hours=8))).date()
    path=MEM/'证据'
    assert (MEM/'续写_20261128.py').is_file() and path.is_dir()
    data={'code/System1228/'+f:(HERE/f).read_bytes() for f in FILES}
    listing={k:sha(v) for k,v in sorted(data.items())}
    manifest=json.dumps(listing,ensure_ascii=False,indent=2).encode()
    key=sha(manifest)[:16]
    fp=path/('System1228_'+key+'_261228.zip')
    if not fp.exists():
        with tempfile.NamedTemporaryFile(dir=MEM,delete=False) as tmp:
            with ZipFile(tmp,'w',ZIP_DEFLATED) as z:
                for k,v in data.items():
                    z.writestr(k,v)
                z.writestr('SHA256_261228.json',manifest)
        Path(tmp.name).replace(fp)
    with ZipFile(fp) as z:
        assert z.testzip() is None and json.loads(z.read('SHA256_261228.json'))==listing
        assert all(z.read(k)==v for k,v in data.items())
    events=[
        dict(id='system1228.request',date='2026-12-28',kind='用户原文',text='[访问链接已移除]这是无卡模式的实例，请你结合我的开题报告构想，完成最后的系统，在segman同级创建一个文件夹命名为System1228，在这个文件夹中构建系统。我跟你说一下我的构思：请你首先查阅相关领域的论文，看看他们如何呈现最终的效果，我个人构思是给出一个页面，这个页面中包含了三样东西分别是最终的分割图+雷达鸟瞰图+文字预警。你不用一定遵循我的构思，如果你有更好的思路可以大胆实现。'),
        dict(id='system1228.'+key,date=day.isoformat(),kind='交接更新',text=(
            '开题 4.2.3、5.1.3 的科研验证原型已单独放在 code/System1228，入口 System1228_261228.html。'
            '保留 #19580 confirmed60，未改 SegMAN 或训练。使用 28 张复测掩膜进行单图回放，新增相机几何、分级围栏、连续边界与可选运动输入。'
            '示例参数未标定，单帧不推断运动。28 组掩膜、前端交互、几何计算和无卡 HTTP 路径已检查。GPU 新图接口、实测距离及预警准确率仍待单独验证。'
            '工程与离线页面位于 证据/'+fp.name+'。源码清单及操作步骤见 README_261228.md。'))
    ]
    subprocess.run([sys.executable,str(MEM/'续写_20261128.py'),'--append'],check=True,
                   text=True,input=json.dumps(events,ensure_ascii=False))
    outer=MEM/f'对话备份_{day:%Y%m%d}.zip'
    with ZipFile(outer) as z:
        assert z.testzip() is None and z.read('证据/'+fp.name)==fp.read_bytes()
        assert events[-1]['id'] in z.read(f'项目进展_{day:%Y%m%d}.txt').decode()
        assert events[0]['id'] in z.read('对话_20261228.jsonl').decode()
    print('Verified',len(listing),'files',fp.name,sha(fp.read_bytes()),outer.name)

if __name__=='__main__':
    archive()
