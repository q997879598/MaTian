"""Fetch or verify the exact DINOv2-L/14 weights used in the native-detail experiment."""
import fcntl
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from native_expert_261129 import PRETRAIN
from prepare_dinov2_261129 import copy_digest

SOURCE='https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_pretrain.pth'
SHA256='d5383ea8f4877b2472eb973e0fd72d557c7da5d3611bd527ceeb1d7162cbf428'


def main():
    PRETRAIN.parent.mkdir(exist_ok=True,parents=True)
    with (PRETRAIN.parent/'prepare_large_261129.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if PRETRAIN.is_file():
            with PRETRAIN.open('rb') as src:
                if copy_digest(src)!=SHA256:raise ValueError('Existing pretrained weights have unexpected SHA-256')
        else:
            tmp=None
            try:
                with NamedTemporaryFile(dir=PRETRAIN.parent,delete=False) as out:
                    tmp=Path(out.name)
                    with urlopen(SOURCE,timeout=90) as src:
                        if copy_digest(src,out)!=SHA256:raise ValueError('Downloaded weights failed SHA-256 validation')
                os.replace(tmp,PRETRAIN)
            finally:
                if tmp is not None:tmp.unlink(missing_ok=True)
    print('Verified DINOv2-L/14',SHA256,flush=True)


if __name__=='__main__':main()
