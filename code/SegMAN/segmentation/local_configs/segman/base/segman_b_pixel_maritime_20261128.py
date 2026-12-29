_base_ = ['./segman_b_scale_refine_20261127.py']
custom_imports = dict(imports=['mmseg.datasets.matian_views_20261120',
                              'mmseg.models.segmentors.pixel_maritime_20261128'],
                      allow_failed_imports=False)
model = dict(type='PixelMaritime20261128')
work_dir = 'outputs/segman_b_pixel_maritime_20261128'
