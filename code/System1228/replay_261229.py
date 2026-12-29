"""Validate the standalone page, rebuild its UI, or recompute counts from the per-frame CSV."""
from argparse import ArgumentParser
from base64 import b64decode
import csv
from http.client import HTTPConnection
from io import BytesIO
import json
from pathlib import Path
from threading import Thread
from PIL import Image

from build_261228 import HERE, PAGE
from serve_261228 import ROOT, Handler, ThreadingHTTPServer, encode, prepare


def scores():
    run = ROOT / 'outputs/segman_native_detail_261129'
    result = json.loads((run / 'supported_zoom_validation_261129.json').read_text(encoding='utf8'))
    with (run / 'supported_zoom_frames_261129.csv').open(encoding='utf8', newline='') as fp:
        rows = [row for row in csv.DictReader(fp) if row['method'] == 'confirmed60']
    for key, count in [('validation', 198), ('fog', 12)]:
        subset = [r for r in rows if key == 'validation' or r['fog'] == 'True']
        totals = {k: sum(int(row[k]) for row in subset) for k in ('TP', 'FP', 'FN')}
        if len(subset) != count or len({r['image'] for r in subset}) != count:
            raise ValueError('Missing or duplicate records: ' + key)
        if any(result[key]['confirmed60'][k] != v for k, v in totals.items()):
            raise ValueError('Score mismatch: ' + key)
        print(key, count, totals)


def check():
    page = PAGE.read_text(encoding='utf8')
    scenes = page.split('const scenes=', 1)[1].split(';</script>', 1)[0]
    records = json.loads(scenes)
    if len(records) != 28:
        raise ValueError('Expected 28 cached scenes')
    for i, row in enumerate(records, 1):
        if row['key'] != f'{i:02d}' or row['source'] != '#19580':
            raise ValueError('Scene index or model mismatch')
        raw = b64decode(row['mask'].split(',', 1)[1], validate=True)
        with Image.open(BytesIO(raw)) as mask:
            if mask.mode != 'L' or list(mask.size) != row['size'] or mask.getextrema()[1] > 2:
                raise ValueError('Invalid mask ' + row['key'])
        bgr = prepare(b64decode(row['im'].split(',', 1)[1], validate=True))
        if bgr.shape[2] != 3 or not bgr.flags.c_contiguous:
            raise ValueError('Invalid input image')
        encode(bgr[:, :, 0] % 3, bgr.shape[:2])
    print('PASS | 28 cached photos and full-size label masks')
    return scenes


def http_test():
    with ThreadingHTTPServer(('127.0.0.1', 0), Handler) as server:
        server.gpu = False
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            for path in ('/', '/status'):
                conn = HTTPConnection(*server.server_address, timeout=10)
                conn.request('GET', path)
                res = conn.getresponse()
                data = res.read()
                conn.close()
                valid = data == PAGE.read_bytes() if path == '/' else json.loads(data) == dict(app='System1228', gpu=False)
                if res.status != 200 or not valid:
                    raise ValueError('HTTP failed: ' + path)
        finally:
            server.shutdown()
            thread.join()
    print('PASS | HTTP / and /status')


def render(scenes):
    html = (HERE / 'view_261228.html').read_text(encoding='utf8')
    for asset in ['ui_261228.css', 'geometry_261228.js', 'app_261228.js']:
        html = html.replace('@@' + asset + '@@', (HERE / asset).read_text(encoding='utf8'))
    return html.replace('@@gallery@@', scenes)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--rebuild', type=Path, help='New HTML using the embedded gallery and current UI sources')
    args = parser.parse_args()
    scenes = check()
    scores()
    http_test()
    html = render(scenes)
    if args.rebuild:
        with args.rebuild.open('x', encoding='utf8', newline='') as fp:
            fp.write(html)
        print('Wrote', args.rebuild)
    elif html != PAGE.read_text(encoding='utf8'):
        raise SystemExit('Page and UI sources differ. Use --rebuild PATH to generate a new page.')
    else:
        print('PASS | UI sources match the standalone page')
