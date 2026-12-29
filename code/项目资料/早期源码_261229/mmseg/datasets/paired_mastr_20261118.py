from pathlib import Path

import cv2
import mmcv
import numpy as np

from .builder import DATASETS, PIPELINES
from .mastr import MaSTr1325Dataset
from ..core.evaluation.metrics import intersect_and_union


@PIPELINES.register_module()
class PackWeatherPair20261118:
    """Load the clear counterpart; preserve geometric alignment and RGB normalization."""

    def __init__(self, mean, std, flip_prob=0.5):
        self.mean = np.asarray(mean, dtype=np.float32)
        self.std = np.asarray(std, dtype=np.float32)
        self.flip_prob = flip_prob

    def __call__(self, results):
        fog = results['img']
        path = Path(results['filename'])
        if not path.stem.endswith('_fog'):
            raise ValueError(f'Expected fog anchor: {path}')
        clear_path = path.with_name(path.stem[:-4] + '_clear' + path.suffix)
        clear = mmcv.imread(str(clear_path))
        labels = results['gt_semantic_seg']
        if clear.shape != fog.shape or fog.shape[:2] != labels.shape:
            raise ValueError(f'Unaligned pair: {path}')
        flip = np.random.random() < self.flip_prob
        if flip:
            clear, fog = clear[:, ::-1], fog[:, ::-1]
            results['gt_semantic_seg'] = labels[:, ::-1].copy()
        normalized = [mmcv.imnormalize(np.ascontiguousarray(x), self.mean, self.std,
                                       to_rgb=True) for x in (clear, fog)]
        results.update(img=np.concatenate(normalized, axis=2), flip=flip,
                       flip_direction='horizontal' if flip else None,
                       pad_shape=fog.shape, scale_factor=1.0,
                       img_norm_cfg=dict(mean=self.mean, std=self.std, to_rgb=True))
        return results


@DATASETS.register_module()
class PairedMaSTr20261118(MaSTr1325Dataset):
    def __init__(self, paired=False, **kwargs):
        super().__init__(**kwargs)
        if paired:
            names = {info['filename'] for info in self.img_infos}
            anchors = [i for i in self.img_infos if i['filename'].endswith('_fog.jpg')]
            counterparts = {i['filename'][:-8] + '_clear.jpg' for i in anchors}
            if len(anchors) * 2 != len(self.img_infos) or counterparts != {
                    name for name in names if name.endswith('_clear.jpg')}:
                raise ValueError('Training split must contain both views of each scene.')
            self.img_infos = anchors

    def pre_eval(self, preds, indices):
        preds = preds if isinstance(preds, list) else [preds]
        indices = indices if isinstance(indices, list) else [indices]
        records = []
        for pred, idx in zip(preds, indices):
            gt = self.get_gt_seg_map_by_idx(idx)
            areas = intersect_and_union(pred, gt, len(self.CLASSES), self.ignore_index)
            # Native-resolution water pixels up to eight rows above a GT obstacle.
            obstacle = (gt == 0).astype(np.uint8)
            above = cv2.dilate(obstacle, np.ones((9, 1), np.uint8), anchor=(0, 0))
            water = (above != 0) & (gt == 1)
            n, ids, stats, _ = cv2.connectedComponentsWithStats(obstacle, connectivity=8)
            sizes = stats[1:, cv2.CC_STAT_AREA]
            hits = np.bincount(ids[pred == 0], minlength=n)[1:]
            small = sizes <= 64
            # A tiny GT component is recovered when half its area is labeled obstacle.
            found = np.count_nonzero(small & (2 * hits >= sizes))
            p = ((pred == 0) & (gt != self.ignore_index)).astype(np.uint8)
            k, regions, pstats, _ = cv2.connectedComponentsWithStats(p, connectivity=8)
            over_water = np.bincount(regions[gt == 1], minlength=k)[1:]
            psizes = pstats[1:, cv2.CC_STAT_AREA]
            speckles = np.count_nonzero((psizes <= 64) & (psizes == over_water))
            counts = [np.count_nonzero(water & (pred == 2)), water.sum(),
                      found, small.sum(), speckles, 1]
            weather = 'fog' if self.img_infos[idx]['filename'].endswith('_fog.jpg') else 'clear'
            records.append((weather, areas, counts))
        return records

    def evaluate(self, results, metric='mIoU', logger=None, **kwargs):
        if not isinstance(results[0], tuple) or len(results[0]) != 3:
            return super().evaluate(results, metric, logger, **kwargs)
        scores = super().evaluate([r[1] for r in results], metric, logger, **kwargs)
        for weather in ('clear', 'fog'):
            group = [r for r in results if r[0] == weather]
            if not group:
                continue
            intersection = np.sum([r[1][0].numpy() for r in group], axis=0)
            union = np.sum([r[1][1].numpy() for r in group], axis=0)
            iou = np.divide(intersection, union, out=np.full(3, np.nan), where=union > 0)
            errors, water, found, small, speckles, images = np.sum([r[2] for r in group], axis=0)
            scores.update({
                weather + '_mIoU': float(np.nanmean(iou)),
                weather + '_obstacle_IoU': float(iou[0]),
                weather + '_water_above_as_sky': errors / water if water else float('nan'),
                weather + '_small_component_recall': found / small if small else float('nan'),
                weather + '_water_speckles_per_image': speckles / images})
        return scores
