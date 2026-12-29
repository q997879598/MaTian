_base_ = ['./segman_b_obstacle_fusion_20261120.py']
custom_imports = dict(imports=[
    'mmseg.datasets.matian_views_20261120','mmseg.models.decode_heads.waterline_20261119',
    'mmseg.models.segmentors.region_fusion_20261120'], allow_failed_imports=False)
model=dict(type='RegionFusion20261120')
work_dir='outputs/segman_b_region_fusion_20261120'
