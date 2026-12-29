"""Round-trip test using known inputs. Does not start a GPU task."""
import argparse
import hashlib
from http.client import HTTPConnection
from io import BytesIO
from pathlib import Path
import json
import threading
from zipfile import ZipFile
from PIL import Image
import numpy as np
from serve_261228 import Handler, ThreadingHTTPServer, prepare, encode
from build_261228 import CACHE, PAGE

DIGEST = '8a077d4f26c924361ada13e35baf9a1c292fd686b0f043980d10c7c565967b9d'

def check(cache):
    assert hashlib.sha256(cache.read_bytes()).hexdigest() == DIGEST
    data = PAGE.read_text(encoding='utf8')
    assert '@@' not in data
    rows = json.loads(data.split('const scenes=',1)[1].split(';</script>',1)[0])
    from base64 import b64decode
    with ZipFile(cache) as z:
        assert len(rows) == 28 and z.testzip() is None
        for s in rows:
            raw = z.read(s['key']+'a.png')
            assert raw == b64decode(s['mask'].split(',',1)[1])
            m = np.array(Image.open(BytesIO(raw)))
            assert m.shape == tuple(s['size'][::-1]) and m.max() <= 2
        x = prepare(z.read('03.jpg'))
        y = np.array(Image.open(BytesIO(z.read('03a.png'))))
        assert x.flags.c_contiguous and x.dtype == np.uint8
        assert np.array_equal(y,np.array(Image.open(BytesIO(encode(y,x.shape[:2])))))
    with ThreadingHTTPServer(('127.0.0.1',0), Handler) as server:
        server.gpu = False
        t=threading.Thread(target=server.serve_forever,daemon=True)
        t.start()
        try:
            def call(method, route, code, headers=None):
                client=HTTPConnection('127.0.0.1',server.server_port,timeout=20)
                client.request(method,route,headers=headers or {})
                res=client.getresponse()
                assert res.status == code, res.status
                body=res.read()
                client.close()
                return body
            assert call('GET','/',200) == PAGE.read_bytes()
            assert json.loads(call('GET','/status',200)) == {'app':'System1228','gpu':False}
            call('GET','/../README.md',404)
            call('GET','/',403,{'Host':'invalid.example'})
            call('POST','/predict',403)
            call('POST','/predict',503,{'X-System1228':'1'})
        finally:
            server.shutdown()
            t.join()
    print('PASS | #19580 masks 28/28 | image and label IO | offline HTTP checks')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--gallery',type=Path,default=CACHE)
    check(parser.parse_args().gallery)
