"""Headless CPU replay, real browser timings, injected timeout and stale-file tests."""

import argparse, json, os, platform, tempfile, shutil, threading
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright
from monitor_261230 import server, H


def run(playwright, out):
    b = playwright.chromium.launch(executable_path=shutil.which("chromium"), args=["--no-sandbox"])
    args = SimpleNamespace(
        port=0, camera=None, image=None, mask=None, gpu=False, max_age=30, sync_ms=500
    )
    srv = server(args)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        tab = b.new_page(viewport=dict(width=1440, height=970))
        tab.set_default_timeout(65000)
        tab.on("pageerror", lambda e: print("pageerror", e, flush=True))
        tab.goto(f"http://127.0.0.1:{srv.server_port}/")
        tab.wait_for_function("logs.length>0")
        assert tab.evaluate("logs[0].status") == "ok"
        # One true three-second timer series, followed by a complete sequential replay.
        tab.evaluate("el('start').click()")
        tab.wait_for_function("logs.filter(x=>x.status==='ok').length>=5")
        tab.evaluate("el('start').click()")
        tab.wait_for_function("!active")
        tab.evaluate("async()=>{while(cursor<28) await sample()}")
        data = tab.evaluate("logs.map(({data,...item})=>({...item,n:data?.length}))")
        skips = sum(x["status"] == "skip" for x in data)
        data = [x for x in data if x["status"] != "skip"]
        print("replay", [(x["key"], x["status"]) for x in data], flush=True)
        assert len(data) == 28 and all(x["status"] == "ok" and x["input"] <= x["display"] for x in data)
        assert len({x["key"] for x in data}) == 28 and sum(x["n"] for x in data) == 51
        assert tab.evaluate("Zones.assess({u:40,v:60},100,100,null).state") == "无法可靠定位"
        assert (
            tab.evaluate("Zones.assess({u:40,v:50},100,100,{...Zones.demo,horizon:50}).state")
            == "无法可靠定位"
        )
        tab.evaluate("async()=>{await Promise.all([sample(),sample()])}")
        assert tab.evaluate("logs.at(-2).status") == "skip"
        with tempfile.TemporaryDirectory() as d:
            args.image = Path(d) / "input_261230.png"
            args.mask = Path(d) / "mask_261230.png"
            im = np.full((240, 320, 3), 147, dtype=np.uint8)
            m = np.ones((240, 320), np.uint8)
            Image.fromarray(im).save(args.image)
            Image.fromarray(m).save(args.mask)
            tab.evaluate("async()=>{live=true;await sample()}")
            assert tab.evaluate("logs.at(-1).data.length") == 0
            tab.evaluate("sample()")
            assert tab.evaluate("logs.at(-1).status") == "unchanged"
            m[110:150, 80:100] = 0
            m[120:155, 190:210] = 0
            im[:] = 36
            Image.fromarray(im).save(args.image)
            Image.fromarray(m).save(args.mask)
            tab.evaluate("sample()")
            assert tab.evaluate(
                "logs.at(-1).data.length===2 && logs.at(-1).data.every(p=>p.joint.state==='无法可靠定位')"
            )
            os.utime(args.image, (1, 1))
            tab.evaluate("sample()")
            assert "过期" in tab.inner_text("#banner")
            args.image.unlink()
            tab.evaluate("sample()")
            assert "无法读取" in tab.inner_text("#banner")
            tab.evaluate("""async()=>{el('limit').value=.1;const f=window.fetch;
              window.fetch=(u,opt)=>new Promise((res,rej)=>opt.signal.addEventListener('abort',()=>rej(new DOMException('test','AbortError'))));
              await sample();window.fetch=f}""")
            assert tab.evaluate(
                "logs.at(-1).status==='timeout' && !active && el('rows').childElementCount===0"
            )
        x = np.array([i["total_ms"] for i in data[1:]])
        result = dict(
            browser=b.version,
            os=platform.system(),
            architecture=platform.machine(),
            period_s=3,
            period_skips=skips,
            intervals_ms=np.diff([r["input"] for r in data[1:5]]).tolist(),
            cold_ms=data[0]["total_ms"],
            mean_ms=x.mean(),
            p50_ms=float(np.percentile(x, 50)),
            p95_ms=float(np.percentile(x, 95)),
            frames=data,
            tests=[
                "28 cached scenes",
                "single-flight skip",
                "no contact",
                "two uncalibrated targets",
                "unchanged",
                "stale",
                "missing",
                "abort timeout",
                "invalid ray",
            ],
        )
        out.mkdir(exist_ok=True, parents=True)
        (out / "monitor_test_261230.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
        print({k: v for k, v in result.items() if k != "frames"})
    finally:
        b.close()
        srv.shutdown()
        srv.server_close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=H / "tables_261230")
    with sync_playwright() as pw:
        run(pw, p.parse_args().out)
