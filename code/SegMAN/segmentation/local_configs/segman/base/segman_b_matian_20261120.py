_base_ = ['./segman_b_lars_improved_20261119.py']

custom_imports = dict(imports=[
    'mmseg.datasets.matian_views_20261120',
    'mmseg.models.decode_heads.waterline_20261119',
    'mmseg.models.segmentors.waterline_scales_20261119'], allow_failed_imports=False)
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', imdecode_backend='pillow'),
    dict(type='MaTianViews20261120', fog_dir='data/MaTianTrain/fog',
         mean=[123.675,116.28,103.53], std=[58.395,57.12,57.375]),
    dict(type='DefaultFormatBundle'),
    dict(type='Collect', keys=['img','gt_semantic_seg'])]
data = dict(train=dict(data_root='data/MaTianTrain', img_dir='images', ann_dir='masks',
                       split='train_20261120.txt', pipeline=train_pipeline))
load_from = 'outputs/segman_b_lars_improved_20261119/best_mIoU_iter_16000.pth'
optimizer = dict(lr=0.000015)
lr_config = dict(warmup_iters=60)
runner = dict(max_iters=1800)
evaluation = dict(interval=600)
checkpoint_config = dict(interval=600, max_keep_ckpts=1)
work_dir = 'outputs/segman_b_matian_20261120'

