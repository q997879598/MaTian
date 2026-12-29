_base_ = ['./segman_b_region_offset_20261120.py']
custom_imports = dict(imports=['mmseg.datasets.matian_views_20261120',
                              'mmseg.models.decode_heads.waterline_20261119',
                              'mmseg.models.segmentors.dynamic_detail_20261124'],
                      allow_failed_imports=False)
model = dict(type='DynamicDetail20261124')
test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='MultiScaleFlipAug', img_scale=[(512,384),(768,576),(1280,960),(1920,1440)],
         flip=False, transforms=[
             dict(type='Resize',keep_ratio=True),dict(type='RandomFlip'),
             dict(type='Normalize',mean=[123.675,116.28,103.53],std=[58.395,57.12,57.375],to_rgb=True),
             dict(type='Pad',size_divisor=32),dict(type='ImageToTensor',keys=['img']),
             dict(type='Collect',keys=['img'])])]
data = dict(val=dict(pipeline=test_pipeline),test=dict(pipeline=test_pipeline))
work_dir = 'outputs/segman_b_dynamic_detail_20261124'
