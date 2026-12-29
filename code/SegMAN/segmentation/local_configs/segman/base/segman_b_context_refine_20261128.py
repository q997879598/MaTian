_base_ = ['./segman_b_joint_maritime_20261124.py']
custom_imports = dict(imports=['mmseg.datasets.matian_views_20261120',
                              'mmseg.models.segmentors.context_refine_20261128'],
                      allow_failed_imports=False)
model = dict(type='ContextRefine20261128')
meta_keys = ('filename','ori_filename','ori_shape','img_shape','pad_shape','scale_factor',
             'flip','flip_direction','img_norm_cfg','original_bgr')
test_pipeline = [
    dict(type='LoadImageFromFile'),dict(type='KeepOriginalColor20261128'),
    dict(type='MultiScaleFlipAug',img_scale=[(512,384),(768,576),(1280,960)],flip=False,
         transforms=[dict(type='Resize',keep_ratio=True),dict(type='RandomFlip'),
                     dict(type='Normalize',mean=[123.675,116.28,103.53],std=[58.395,57.12,57.375],to_rgb=True),
                     dict(type='Pad',size_divisor=32),dict(type='ImageToTensor',keys=['img']),
                     dict(type='Collect',keys=['img'],meta_keys=meta_keys)])]
data = dict(val=dict(pipeline=test_pipeline),test=dict(pipeline=test_pipeline))
work_dir = 'outputs/segman_b_context_refine_20261128'
