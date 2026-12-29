_base_ = ['./segman_b_waterline_multiscale_20261119.py']

custom_imports = dict(imports=[
    'mmseg.datasets.paired_mastr_20261118',
    'mmseg.models.decode_heads.waterline_20261119',
    'mmseg.models.segmentors.waterline_scales_20261119'], allow_failed_imports=False)
model = dict(type='WaterlineScales20261119')
