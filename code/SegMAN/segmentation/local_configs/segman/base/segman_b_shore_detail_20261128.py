_base_ = ['./segman_b_pixel_maritime_20261128.py']
custom_imports = dict(imports=['mmseg.datasets.matian_views_20261120',
                              'mmseg.models.segmentors.shore_detail_20261128'],
                      allow_failed_imports=False)
model = dict(type='ShoreDetail20261128')
work_dir = 'outputs/segman_b_shore_detail_20261128'
