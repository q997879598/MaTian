"""Local-only, on-demand #19580 inference. No training and no uploaded files on disk."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import os
from pathlib import Path
import sys
import threading
import traceback
from PIL import Image, ImageOps, UnidentifiedImageError
import numpy as np
from build_261228 import PAGE, HERE

ROOT = HERE.parent / 'SegMAN' / 'segmentation'
LOCK = threading.Lock()
MODEL = None

def prepare(raw):
    with Image.open(BytesIO(raw), formats=('JPEG','PNG')) as src:
        w,h=src.size
        if min(w,h)<32 or max(w,h)>8192 or w*h>16_000_000 or max(w,h)>5*min(w,h):
            raise ValueError('Unsupported size')
        if getattr(src,'n_frames',1)!=1:
            raise ValueError('One still frame required')
        picture=ImageOps.exif_transpose(src).convert('RGB')
        return np.ascontiguousarray(np.asarray(picture)[:,:,::-1])

def encode(labels,shape):
    if labels.dtype!=np.uint8 or labels.shape!=shape or labels.max()>2:
        raise ValueError('Invalid #19580 output')
    out=BytesIO()
    Image.fromarray(labels).save(out,format='PNG')
    return out.getvalue()

def predict(bgr):
    global MODEL
    with LOCK:
        if MODEL is None:
            from supported_zoom_261129 import SupportedZoom
            MODEL=SupportedZoom()
        return encode(MODEL.predict(bgr,'confirmed60'),bgr.shape[:2])

def init_gpu():
    if not (ROOT/'tools'/'supported_zoom_261129.py').is_file():
        raise SystemExit('Missing adjacent SegMAN/segmentation')
    import torch
    if not torch.cuda.is_available():
        raise SystemExit('CUDA not available. Restart without --gpu for replay.')
    os.chdir(ROOT)
    sys.path[:0]=[str(ROOT/'tools'),str(ROOT)]
    from supported_zoom_261129 import SupportedZoom
    print('CUDA |',torch.cuda.get_device_name(), '| confirmed60 · load on first request',flush=True)

class Handler(BaseHTTPRequestHandler):
    def reply(self,status,raw=b'',mime='text/plain'):
        self.send_response(status)
        self.send_header('Content-Type',mime)
        self.send_header('Content-Length',str(len(raw)))
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('X-Frame-Options','DENY')
        self.send_header('Referrer-Policy','no-referrer')
        self.end_headers()
        self.wfile.write(raw)

    def allowed(self):
        p=self.server.server_port
        host=self.headers.get('Host')
        return host in (f'localhost:{p}',f'127.0.0.1:{p}') and self.headers.get('Origin') in (None,'http://'+host)

    def do_GET(self):
        if not self.allowed():return self.reply(403)
        if self.path=='/':return self.reply(200,PAGE.read_bytes(),'text/html; charset=utf-8')
        if self.path=='/status':
            data=json.dumps(dict(app='System1228',gpu=self.server.gpu)).encode()
            return self.reply(200,data,'application/json')
        self.reply(404)

    def do_POST(self):
        if not self.allowed() or self.headers.get('X-System1228')!='1':return self.reply(403)
        if self.path!='/predict':return self.reply(404)
        if not self.server.gpu:return self.reply(503,b'GPU disabled')
        try:n=int(self.headers.get('Content-Length','0'))
        except ValueError:return self.reply(400)
        if not 0<n<=20*1024**2:return self.reply(413)
        try:bgr=prepare(self.rfile.read(n))
        except (ValueError,UnidentifiedImageError,Image.DecompressionBombError,OSError):return self.reply(400)
        try:out=predict(bgr)
        except Exception:
            traceback.print_exc()
            return self.reply(500,b'Inference failed')
        self.reply(200,out,'image/png')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--gpu',action='store_true',help='Enable #19580 only on a compatible CUDA server')
    ap.add_argument('--port',type=int,default=8728)
    args=ap.parse_args()
    if not PAGE.is_file():raise SystemExit('Run build_261228.py first')
    if args.gpu:init_gpu()
    with ThreadingHTTPServer(('127.0.0.1',args.port),Handler) as server:
        server.gpu=args.gpu
        print(f'System1228 at http://127.0.0.1:{server.server_port}/',flush=True)
        try:server.serve_forever()
        except KeyboardInterrupt:pass
