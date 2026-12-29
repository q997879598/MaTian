"""Fetch and verify the frozen #19580 model. No third-party imports for download/check."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
SEG = HERE.parent / 'SegMAN' / 'segmentation'
RUN = SEG / 'outputs/segman_native_detail_261129'
RELEASE = 'https://github.com/q997879598/MaTian/releases/download/segman-19580-261229/'
SOURCES = {
    'best_pixel_maritime_20261128.pth': RELEASE + 'best_pixel_maritime_20261128.pth',
    'expert_261129.pth': RELEASE + 'expert_261129.pth',
    'best_native_261129.pth': RELEASE + 'best_native_261129.pth',
}
for variant in ('vitb14', 'vitl14'):
    name = 'dinov2_' + variant
    SOURCES[name + '_261129.pth'] = f'https://dl.fbaipublicfiles.com/dinov2/{name}/{name}_pretrain.pth'


def digest(path):
    sha = hashlib.sha256()
    with path.open('rb') as fp:
        for block in iter(lambda: fp.read(4 << 20), b''):
            sha.update(block)
    return sha.hexdigest()


def verify(path, expected):
    if digest(path) != expected:
        raise ValueError(f'SHA-256 mismatch: {path}. Move the file aside before retrying.')
    print('OK', path.relative_to(SEG) if path.is_relative_to(SEG) else path, flush=True)


def fetch(path, expected, source):
    path.parent.mkdir(exist_ok=True, parents=True)
    print('Fetching', path.name, flush=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        with (source.open('rb') if isinstance(source, Path) else urlopen(source, timeout=120)) as src:
            with staged.open('wb') as fp:
                shutil.copyfileobj(src, fp, 4 << 20)
        verify(staged, expected)
        # Same filesystem, atomic and never replace a pre-existing checkpoint.
        os.link(staged, path)


def check(get=False, local=None):
    model = json.loads((RUN / 'supported_zoom_blind_manifest_261129.json').read_text(encoding='utf8'))['model']
    weights = model['baseline']['weights']
    if model['method'] != 'confirmed60' or {Path(p).name for p in weights} != set(SOURCES):
        raise ValueError('Wrong #19580 manifest')
    for file, sha in model['source_sha256'].items():
        verify(SEG / 'tools' / file, sha)
    missing = []
    for file, sha in weights.items():
        path = SEG / file
        if not path.resolve().is_relative_to(SEG.resolve()) and not path.is_file():
            raise ValueError('Invalid destination: ' + file)
        if path.is_file():
            verify(path, sha)
        elif get:
            fetch(path, sha, local / path.name if local else SOURCES[path.name])
        else:
            missing.append(file)
    if missing:
        raise FileNotFoundError('Run the download command first. Missing files:\n' + '\n'.join(missing))
    print('PASS | #19580 confirmed60 | 5 weights, 2 source files', flush=True)


def setup():
    os.chdir(SEG)
    sys.path[:0] = [str(SEG / 'tools'), str(SEG)]
    os.environ.setdefault('MPLBACKEND', 'Agg')
    import torch
    import mmcv
    import mmseg
    import natten
    import selective_scan_cuda_oflex
    from dino_maritime_261129 import CFG
    from supported_zoom_261129 import SupportedZoom
    if not Path(mmseg.__file__).resolve().is_relative_to(SEG):
        raise RuntimeError('Expected the mmseg fork under ' + str(SEG))
    cfg = mmcv.Config.fromfile(CFG)
    print('torch', torch.__version__, 'mmcv', mmcv.__version__, 'mmseg', mmseg.__file__)
    print('backend', cfg.model.type, 'CUDA', torch.cuda.is_available(),
          'BF16', torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    return torch, SupportedZoom


def predict(image, out):
    from serve_261228 import prepare, encode
    from PIL import Image
    import cv2
    from photo_overlay_261129 import photo_overlay
    torch, model = setup()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('A CUDA device with BF16 support is required for #19580')
    if image.stat().st_size > 20 * 1024**2:
        raise ValueError('Input exceeds 20 MiB')
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    bgr = prepare(image.read_bytes())
    mask = out / (image.stem + '_mask.png')
    overlay = out / (image.stem + '_overlay.png')
    if mask.exists() or overlay.exists():
        raise FileExistsError('Choose an empty output directory: ' + str(out))
    with torch.inference_mode():
        result = model().predict(bgr, 'confirmed60')
    raw = encode(result, bgr.shape[:2])
    tint = photo_overlay(Image.fromarray(bgr[:, :, ::-1].copy()), result)
    out.mkdir(parents=True, exist_ok=True)
    mask.write_bytes(raw)
    tint.save(overlay)
    print(mask, overlay, sep='\n')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest='command', required=True)
    sub.add_parser('check')
    sub.add_parser('env')
    sub.add_parser('download').add_argument('--from-dir', type=Path, help='Offline directory with five files')
    run = sub.add_parser('predict')
    run.add_argument('image', type=Path)
    run.add_argument('--out', type=Path, default=Path('results_261229'))
    args = ap.parse_args()
    if args.command == 'env':
        setup()
        return
    check(args.command == 'download', getattr(args, 'from_dir', None))
    if args.command == 'predict':
        sys.path.insert(0, str(SEG / 'tools'))
        predict(args.image.resolve(), args.out.resolve())


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, RuntimeError) as exc:
        sys.exit(str(exc))
