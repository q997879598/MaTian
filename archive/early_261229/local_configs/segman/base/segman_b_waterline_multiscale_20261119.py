_base_ = ['./segman_b_waterline_20261119.py']

# Average three-class probabilities before argmax. Both sizes see the full scene.
test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='MultiScaleFlipAug', img_scale=[(512, 384), (768, 576)], flip=False,
         transforms=[dict(type='Resize', keep_ratio=True), dict(type='RandomFlip'),
                     dict(type='Normalize', mean=[123.675, 116.28, 103.53],
                          std=[58.395, 57.12, 57.375], to_rgb=True),
                     dict(type='Pad', size_divisor=32), dict(type='ImageToTensor', keys=['img']),
                     dict(type='Collect', keys=['img'])])]
data = dict(val=dict(pipeline=test_pipeline), test=dict(pipeline=test_pipeline))
