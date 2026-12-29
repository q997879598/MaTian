norm_cfg = dict(type='BN', requires_grad=True)
model = dict(
    type='WaterlineScales20261119',
    pretrained=None,
    backbone=dict(
        type='SegMANEncoder_b',
        style='pytorch',
        pretrained='../pretrained/SegMAN_Encoder_b.pth.tar',
        drop_path_rate=0.2),
    decode_head=dict(
        type='WaterlineHead20261119',
        in_channels=[96, 160, 364, 560],
        in_index=[0, 1, 2, 3],
        channels=180,
        dropout_ratio=0.1,
        num_classes=3,
        norm_cfg=dict(type='BN', requires_grad=True),
        align_corners=False,
        decoder_params=dict(embed_dim=128),
        loss_decode=dict(
            type='CrossEntropyLoss',
            use_sigmoid=False,
            loss_weight=1.0,
            avg_non_ignore=True),
        feat_proj_dim=320,
        image_size=512,
        order_weight=0.12,
        use_order=True),
    train_cfg=dict(),
    test_cfg=dict(mode='whole'),
    consistency_weight=0.15,
    confidence=0.8)
dataset_type = 'MaSTr1325Dataset'
data_root = 'data/LaRS_20261119'
img_norm_cfg = dict(
    mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)
crop_size = (512, 512)
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', imdecode_backend='pillow'),
    dict(
        type='MaTianViews20261120',
        fog_dir='data/MaTianTrain/fog',
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375]),
    dict(type='DefaultFormatBundle'),
    dict(type='Collect', keys=['img', 'gt_semantic_seg'])
]
test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(
        type='MultiScaleFlipAug',
        img_scale=[(512, 384), (768, 576)],
        flip=False,
        transforms=[
            dict(type='Resize', keep_ratio=True),
            dict(type='RandomFlip'),
            dict(
                type='Normalize',
                mean=[123.675, 116.28, 103.53],
                std=[58.395, 57.12, 57.375],
                to_rgb=True),
            dict(type='Pad', size_divisor=32),
            dict(type='ImageToTensor', keys=['img']),
            dict(type='Collect', keys=['img'])
        ])
]
data = dict(
    samples_per_gpu=2,
    workers_per_gpu=2,
    train=dict(
        type='MaSTr1325Dataset',
        data_root='data/MaTianTrain',
        img_dir='images',
        ann_dir='masks',
        split='train_20261120.txt',
        img_suffix='.jpg',
        seg_map_suffix='.png',
        pipeline=[
            dict(type='LoadImageFromFile'),
            dict(type='LoadAnnotations', imdecode_backend='pillow'),
            dict(
                type='MaTianViews20261120',
                fog_dir='data/MaTianTrain/fog',
                mean=[123.675, 116.28, 103.53],
                std=[58.395, 57.12, 57.375]),
            dict(type='DefaultFormatBundle'),
            dict(type='Collect', keys=['img', 'gt_semantic_seg'])
        ]),
    val=dict(
        type='MaSTr1325Dataset',
        data_root='data/LaRS_20261119',
        img_dir='val/images',
        ann_dir='val/semantic_masks',
        split=None,
        img_suffix='.jpg',
        seg_map_suffix='.png',
        pipeline=[
            dict(type='LoadImageFromFile'),
            dict(
                type='MultiScaleFlipAug',
                img_scale=[(512, 384), (768, 576)],
                flip=False,
                transforms=[
                    dict(type='Resize', keep_ratio=True),
                    dict(type='RandomFlip'),
                    dict(
                        type='Normalize',
                        mean=[123.675, 116.28, 103.53],
                        std=[58.395, 57.12, 57.375],
                        to_rgb=True),
                    dict(type='Pad', size_divisor=32),
                    dict(type='ImageToTensor', keys=['img']),
                    dict(type='Collect', keys=['img'])
                ])
        ]),
    test=dict(
        type='MaSTr1325Dataset',
        data_root='data/LaRS_20261119',
        img_dir='test/images',
        ann_dir='test/semantic_masks',
        split=None,
        img_suffix='.jpg',
        seg_map_suffix='.png',
        pipeline=[
            dict(type='LoadImageFromFile'),
            dict(
                type='MultiScaleFlipAug',
                img_scale=[(512, 384), (768, 576)],
                flip=False,
                transforms=[
                    dict(type='Resize', keep_ratio=True),
                    dict(type='RandomFlip'),
                    dict(
                        type='Normalize',
                        mean=[123.675, 116.28, 103.53],
                        std=[58.395, 57.12, 57.375],
                        to_rgb=True),
                    dict(type='Pad', size_divisor=32),
                    dict(type='ImageToTensor', keys=['img']),
                    dict(type='Collect', keys=['img'])
                ])
        ]))
log_config = dict(
    interval=20, hooks=[dict(type='TextLoggerHook', by_epoch=False)])
dist_params = dict(backend='nccl')
log_level = 'INFO'
load_from = 'outputs/segman_b_lars_improved_20261119/best_mIoU_iter_16000.pth'
resume_from = None
workflow = [('train', 1)]
cudnn_benchmark = True
optimizer = dict(
    type='AdamW',
    lr=1.5e-05,
    weight_decay=0.01,
    paramwise_cfg=dict(
        custom_keys=dict(backbone=dict(lr_mult=0.1)), norm_decay_mult=0.0))
optimizer_config = dict(grad_clip=dict(max_norm=5.0, norm_type=2))
lr_config = dict(
    policy='poly',
    warmup='linear',
    warmup_iters=60,
    warmup_ratio=1e-06,
    power=1.0,
    min_lr=0.0,
    by_epoch=False)
runner = dict(type='IterBasedRunner', max_iters=1800)
checkpoint_config = dict(by_epoch=False, interval=600, max_keep_ckpts=1)
evaluation = dict(
    interval=600,
    pre_eval=True,
    metric='mIoU',
    save_best='mIoU',
    rule='greater')
custom_imports = dict(
    imports=[
        'mmseg.datasets.matian_views_20261120',
        'mmseg.models.decode_heads.waterline_20261119',
        'mmseg.models.segmentors.waterline_scales_20261119'
    ],
    allow_failed_imports=False)
work_dir = 'outputs/segman_b_matian_20261120'
find_unused_parameters = False
gpu_ids = [0]
auto_resume = False
