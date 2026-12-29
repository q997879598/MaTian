import cv2
import mmcv
import numpy as np

from .builder import PIPELINES


@PIPELINES.register_module()
class LaRSViews20261119:
    """Make aligned original and low-contrast views from one official training frame."""

    def __init__(self, mean, std, width=512, height=384):
        self.mean = np.array(mean, np.float32)
        self.std = np.array(std, np.float32)
        self.width = width
        self.height = height

    def __call__(self, results):
        image, label = results['img'], results['gt_semantic_seg']
        h, w = image.shape[:2]
        if label.shape != (h, w):
            raise ValueError(f"Unaligned semantic mask: {results['filename']}")
        ratio = min(self.width / w, self.height / h)
        size = (max(1, round(w * ratio)), max(1, round(h * ratio)))
        image = cv2.resize(image, size, interpolation=cv2.INTER_AREA if ratio < 1 else cv2.INTER_LINEAR)
        label = cv2.resize(label, size, interpolation=cv2.INTER_NEAREST)
        flip = np.random.random() < .5
        if flip:
            image = np.ascontiguousarray(image[:, ::-1])
            label = label[:, ::-1]
        retention = np.random.uniform(.55, .95)
        second = image.astype(np.float32) * retention + np.random.uniform(200, 245) * (1 - retention)
        canvas = np.zeros((self.height, self.width, 6), np.float32)
        for offset, view in [(0, image), (3, second)]:
            canvas[:size[1], :size[0], offset:offset+3] = mmcv.imnormalize(view, self.mean, self.std, to_rgb=True)
        target = np.full((self.height, self.width), 255, np.uint8)
        target[:size[1], :size[0]] = label
        results.update(img=canvas, gt_semantic_seg=target, img_shape=image.shape,
                       pad_shape=(self.height, self.width, 3), flip=flip,
                       flip_direction='horizontal' if flip else None,
                       scale_factor=np.array([size[0]/w, size[1]/h]*2, np.float32),
                       img_norm_cfg=dict(mean=self.mean, std=self.std, to_rgb=True))
        return results
