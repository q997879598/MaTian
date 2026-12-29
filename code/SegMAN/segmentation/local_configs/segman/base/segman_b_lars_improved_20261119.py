_base_ = ['./segman_b_lars_base_20261119.py']

custom_imports = dict(imports=[
    'mmseg.datasets.lars_views_20261119',
    'mmseg.models.decode_heads.waterline_20261119',
    'mmseg.models.segmentors.waterline_scales_20261119'], allow_failed_imports=False)
model = dict(type='WaterlineScales20261119', consistency_weight=.15, confidence=.8,
             decode_head=dict(type='WaterlineHead20261119',order_weight=.12,use_order=True))
work_dir = 'outputs/segman_b_lars_improved_20261119'
