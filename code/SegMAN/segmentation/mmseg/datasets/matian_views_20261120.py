from pathlib import Path

import cv2
import mmcv

from .builder import PIPELINES
from .lars_views_20261119 import LaRSViews20261119


@PIPELINES.register_module()
class MaTianViews20261120(LaRSViews20261119):
    """Prefer a registered MaSTr fog photograph for the second, aligned RGB view."""
    def __init__(self, fog_dir, **kwargs):
        super().__init__(**kwargs)
        self.fog_dir = Path(fog_dir)
        self.paired = {p.name for p in self.fog_dir.glob('*.jpg')}

    def __call__(self, results):
        name = Path(results['filename']).name
        results = super().__call__(results)
        if name in self.paired:
            paired = cv2.imread(str(self.fog_dir / name))
            if paired is None:
                raise OSError(name)
            height, width = results['img_shape'][:2]
            paired = cv2.resize(paired, (width, height), interpolation=cv2.INTER_AREA)
            if results['flip']:
                paired = cv2.flip(paired, 1)
            results['img'][:height, :width, 3:] = mmcv.imnormalize(paired, self.mean, self.std, to_rgb=True)
        return results

