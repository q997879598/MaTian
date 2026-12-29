_base_ = ['./segman_b_matian_detail_20261120.py']
custom_imports = dict(imports=[
    'mmseg.datasets.matian_views_20261120',
    'mmseg.models.segmentors.obstacle_fusion_20261120',
    'mmseg.models.decode_heads.waterline_20261119'], allow_failed_imports=False)
model = dict(type='ObstacleFusion20261120')
work_dir = 'outputs/segman_b_obstacle_fusion_20261120'
