norm_cfg = dict(type='BN', requires_grad=True)
model = dict(
    type='PairedMaritime20261118',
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
        order_weight=0.0,
        use_order=False),
    train_cfg=dict(),
    test_cfg=dict(mode='whole'),
    confidence=0.8,
    consistency_weight=0.15)
dataset_type = 'MaSTr1325Dataset'
data_root = 'data/MaSTr1325_MIX'
img_norm_cfg = dict(
    mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)
crop_size = (512, 512)
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations'),
    dict(
        type='PackWeatherPair20261118',
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375]),
    dict(type='DefaultFormatBundle'),
    dict(type='Collect', keys=['img', 'gt_semantic_seg'])
]
test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(
        type='MultiScaleFlipAug',
        img_scale=(512, 384),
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
    train=[
        dict(
            type='PairedMaSTr20261118',
            data_root='data/MaSTr1325_MIX',
            img_dir='images',
            ann_dir='masks',
            img_suffix='.jpg',
            seg_map_suffix='.png',
            paired=True,
            split='train_20261118.txt',
            pipeline=[
                dict(type='LoadImageFromFile'),
                dict(type='LoadAnnotations'),
                dict(
                    type='PackWeatherPair20261118',
                    mean=[123.675, 116.28, 103.53],
                    std=[58.395, 57.12, 57.375]),
                dict(type='DefaultFormatBundle'),
                dict(type='Collect', keys=['img', 'gt_semantic_seg'])
            ]),
        dict(
            type='PairedMaSTr20261118',
            data_root='data/ADE_water_20261119',
            img_dir='images',
            ann_dir='masks',
            img_suffix='.jpg',
            seg_map_suffix='.png',
            paired=True,
            split='training.txt',
            pipeline=[
                dict(type='LoadImageFromFile'),
                dict(type='LoadAnnotations'),
                dict(
                    type='PackWeatherPair20261118',
                    mean=[123.675, 116.28, 103.53],
                    std=[58.395, 57.12, 57.375]),
                dict(type='DefaultFormatBundle'),
                dict(type='Collect', keys=['img', 'gt_semantic_seg'])
            ])
    ],
    val=dict(
        type='PairedMaSTr20261118',
        data_root='data/MaSTr1325_MIX',
        img_dir='images',
        ann_dir='masks',
        img_suffix='.jpg',
        seg_map_suffix='.png',
        split='val_20261118.txt',
        pipeline=[
            dict(type='LoadImageFromFile'),
            dict(
                type='MultiScaleFlipAug',
                img_scale=(512, 384),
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
        type='PairedMaSTr20261118',
        data_root='data/MaSTr1325_MIX',
        img_dir='images',
        ann_dir='masks',
        img_suffix='.jpg',
        seg_map_suffix='.png',
        split='val_20261118.txt',
        pipeline=[
            dict(type='LoadImageFromFile'),
            dict(
                type='MultiScaleFlipAug',
                img_scale=(512, 384),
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
load_from = 'outputs/segman_b_paired_fog_20261118/best_fog_mIoU_iter_28100.pth'
resume_from = None
workflow = [('train', 1)]
cudnn_benchmark = False
optimizer = dict(
    type='AdamW',
    lr=3.5e-05,
    weight_decay=0.01,
    paramwise_cfg=dict(
        custom_keys=dict(backbone=dict(lr_mult=0.1)), norm_decay_mult=0.0))
optimizer_config = dict(grad_clip=dict(max_norm=5.0, norm_type=2))
lr_config = dict(
    policy='poly',
    warmup='linear',
    warmup_iters=20,
    warmup_ratio=1e-06,
    power=1.0,
    min_lr=0.0,
    by_epoch=False)
runner = dict(type='IterBasedRunner', max_iters=400)
checkpoint_config = dict(
    by_epoch=False, interval=400, max_keep_ckpts=1, save_optimizer=False)
evaluation = dict(
    interval=400,
    metric='mIoU',
    save_best='fog_mIoU',
    start=400,
    pre_eval=True,
    rule='greater')
custom_imports = dict(
    imports=[
        'mmseg.datasets.paired_mastr_20261118',
        'mmseg.models.segmentors.paired_maritime_20261118',
        'mmseg.models.decode_heads.waterline_20261119'
    ],
    allow_failed_imports=False)
pair_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations'),
    dict(
        type='PackWeatherPair20261118',
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375]),
    dict(type='DefaultFormatBundle'),
    dict(type='Collect', keys=['img', 'gt_semantic_seg'])
]
work_dir = 'outputs/segman_b_waterline_control_20261119'
find_unused_parameters = False
gpu_ids = [0]
auto_resume = False
