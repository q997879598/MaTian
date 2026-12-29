"""Fetch or verify the exact public Meta weights used by this experiment."""
import fcntl
import hashlib
import os
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from dino_maritime_261129 import PRETRAIN

URL = 'https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth'
SHA256 = '0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73'


def copy_digest(inp, out=None):
    digest = hashlib.sha256()
    for b in iter(lambda:inp.read(4*1024*1024),b''):
        digest.update(b)
        if out is not None:
            out.write(b)
    return digest.hexdigest()


if __name__=='__main__':
    PRETRAIN.parent.mkdir(exist_ok=True,parents=True)
    with (PRETRAIN.parent/'pretrain_261129.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if PRETRAIN.exists():
            with PRETRAIN.open('rb') as f:
                if copy_digest(f)!=SHA256:
                    raise ValueError(f'Existing file has an unexpected checksum: {PRETRAIN}')
        else:
            tmp = None
            try:
                with NamedTemporaryFile(dir=PRETRAIN.parent,delete=False) as f:
                    tmp = f.name
                    with urlopen(URL,timeout=60) as src:
                        if copy_digest(src,f)!=SHA256:
                            raise ValueError('Downloaded weights failed checksum verification.')
                os.replace(tmp,PRETRAIN)
            finally:
                if tmp and os.path.exists(tmp):
                    os.unlink(tmp)
    print('Verified',SHA256,PRETRAIN)
