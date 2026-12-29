"""Render aligned LaRS labels as a translucent tint on a photographic RGB image."""
import numpy as np
from PIL import Image

COLORS = ((247, 195, 37), (41, 167, 224), (90, 75, 164))
DEFAULT_OPACITY = 0.28
LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)


def photo_overlay(image, labels, opacity=DEFAULT_OPACITY):
    if not 0 <= opacity <= 1:
        raise ValueError('Opacity must be between 0 and 1')
    rgb = np.asarray(image.convert('RGB'))
    labels = np.asarray(labels)
    if labels.shape != rgb.shape[:2] or labels.dtype.kind not in 'uib' or labels.max() > 2 or labels.min() < 0:
        raise ValueError('Expected a same-size class mask containing only 0, 1, 2')
    if opacity == 0:
        return image.convert('RGB').copy()

    boundary = np.zeros(labels.shape, dtype=bool)
    boundary[1:] |= labels[1:] != labels[:-1]
    boundary[:, 1:] |= labels[:, 1:] != labels[:, :-1]
    palette = np.array(COLORS, dtype=np.float32)
    palette_luma = palette @ LUMA
    result = np.empty_like(rgb)
    # Tint mostly chroma so that ripples, reflections, hull shading and clouds keep their contrast.
    for y in range(0, labels.shape[0], 128):
        block = slice(y, y + 128)
        original = rgb[block].astype(np.float32)
        ids = labels[block]
        edge = boundary[block]
        alpha = np.where(edge, min(1., opacity * 2), opacity).astype(np.float32)
        keep_light = np.where(edge, .35, .85).astype(np.float32)
        light_delta = (original @ LUMA - palette_luma[ids]) * keep_light
        tint = palette[ids] + light_delta[:, :, None]
        rendered = original + alpha[:, :, None] * (tint - original)
        result[block] = np.clip(np.rint(rendered), 0, 255).astype(np.uint8)
    return Image.fromarray(result)
