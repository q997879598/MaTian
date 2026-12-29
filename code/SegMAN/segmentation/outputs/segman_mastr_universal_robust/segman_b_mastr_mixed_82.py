norm_cfg = dict(type='SyncBN', requires_grad=True)
model = dict(
    type='EncoderDecoder',
    pretrained=None,
    backbone=dict(
        type='SegMANEncoder_b',
        style='pytorch',
        pretrained='/root/autodl-tmp/SegMAN/pretrained/SegMAN_Encoder_b.pth.tar'
    ),
    decode_head=dict(
        type='MaritimeSegMANDecoder',
        in_channels=[96, 160, 364, 560],
        in_index=[0, 1, 2, 3],
        channels=180,
        dropout_ratio=0.1,
        num_classes=3,
        norm_cfg=dict(type='SyncBN', requires_grad=True),
        align_corners=False,
        decoder_params=dict(embed_dim=128),
        loss_decode=[
            dict(type='CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0),
            dict(type='DiceLoss', use_sigmoid=False, loss_weight=3.0)
        ],
        feat_proj_dim=320,
        sampler=None),
    train_cfg=dict(),
    test_cfg=dict(mode='whole'))
dataset_type = 'MaSTr1325Dataset'
data_root = '/root/autodl-tmp/SegMAN/segmentation/data/MaSTr1325'
img_norm_cfg = dict(
    mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)
crop_size = (512, 512)
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations'),
    dict(type='Resize', img_scale=(1325, 954), ratio_range=(0.5, 2.0)),
    dict(type='RandomCrop', crop_size=(512, 512), cat_max_ratio=0.75),
    dict(type='RandomFlip', prob=0.5),
    dict(
        type='PhotoMetricDistortion',
        brightness_delta=32,
        contrast_range=(0.5, 1.5),
        saturation_range=(0.0, 2.0),
        hue_delta=18),
    dict(
        type='Normalize',
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        to_rgb=True),
    dict(type='Pad', size=(512, 512), pad_val=0, seg_pad_val=255),
    dict(type='DefaultFormatBundle'),
    dict(type='Collect', keys=['img', 'gt_semantic_seg'])
]
test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(
        type='MultiScaleFlipAug',
        img_scale=(2048, 2048),
        flip=False,
        transforms=[
            dict(type='Resize', keep_ratio=True),
            dict(type='RandomFlip'),
            dict(
                type='Normalize',
                mean=[123.675, 116.28, 103.53],
                std=[58.395, 57.12, 57.375],
                to_rgb=True),
            dict(type='Pad', size_divisor=32, pad_val=0, seg_pad_val=255),
            dict(type='ImageToTensor', keys=['img']),
            dict(type='Collect', keys=['img'])
        ])
]
data = dict(
    samples_per_gpu=4,
    workers_per_gpu=4,
    train=[
        dict(
            type='MaSTr1325Dataset',
            data_root=None,
            img_dir=
            '/root/autodl-tmp/SegMAN/segmentation/data/MaSTr1325/images',
            ann_dir='/root/autodl-tmp/SegMAN/segmentation/data/MaSTr1325/masks',
            split=
            '/root/autodl-tmp/SegMAN/segmentation/data/MaSTr1325/train_images_clear.txt',
            pipeline=[
                dict(type='LoadImageFromFile'),
                dict(type='LoadAnnotations'),
                dict(
                    type='Resize',
                    img_scale=(1325, 954),
                    ratio_range=(0.5, 2.0)),
                dict(
                    type='RandomCrop',
                    crop_size=(512, 512),
                    cat_max_ratio=0.75),
                dict(type='RandomFlip', prob=0.5),
                dict(
                    type='PhotoMetricDistortion',
                    brightness_delta=32,
                    contrast_range=(0.5, 1.5),
                    saturation_range=(0.0, 2.0),
                    hue_delta=18),
                dict(
                    type='Normalize',
                    mean=[123.675, 116.28, 103.53],
                    std=[58.395, 57.12, 57.375],
                    to_rgb=True),
                dict(type='Pad', size=(512, 512), pad_val=0, seg_pad_val=255),
                dict(type='DefaultFormatBundle'),
                dict(type='Collect', keys=['img', 'gt_semantic_seg'])
            ]),
        dict(
            type='MaSTr1325Dataset',
            data_root=None,
            img_dir=
            '/root/autodl-tmp/SegMAN/segmentation/data/MaSTr1325_Fog/images',
            ann_dir='/root/autodl-tmp/SegMAN/segmentation/data/MaSTr1325/masks',
            split=
            '/root/autodl-tmp/SegMAN/segmentation/data/MaSTr1325_Fog/train_images_fog.txt',
            pipeline=[
                dict(type='LoadImageFromFile'),
                dict(type='LoadAnnotations'),
                dict(
                    type='Resize',
                    img_scale=(1325, 954),
                    ratio_range=(0.5, 2.0)),
                dict(
                    type='RandomCrop',
                    crop_size=(512, 512),
                    cat_max_ratio=0.75),
                dict(type='RandomFlip', prob=0.5),
                dict(
                    type='PhotoMetricDistortion',
                    brightness_delta=32,
                    contrast_range=(0.5, 1.5),
                    saturation_range=(0.0, 2.0),
                    hue_delta=18),
                dict(
                    type='Normalize',
                    mean=[123.675, 116.28, 103.53],
                    std=[58.395, 57.12, 57.375],
                    to_rgb=True),
                dict(type='Pad', size=(512, 512), pad_val=0, seg_pad_val=255),
                dict(type='DefaultFormatBundle'),
                dict(type='Collect', keys=['img', 'gt_semantic_seg'])
            ])
    ],
    val=[
        dict(
            type='MaSTr1325Dataset',
            data_root=None,
            img_dir=
            '/root/autodl-tmp/SegMAN/segmentation/data/MaSTr1325/images',
            ann_dir='/root/autodl-tmp/SegMAN/segmentation/data/MaSTr1325/masks',
            split=
            '/root/autodl-tmp/SegMAN/segmentation/data/MaSTr1325/val_images_clear.txt',
            pipeline=[
                dict(type='LoadImageFromFile'),
                dict(
                    type='MultiScaleFlipAug',
                    img_scale=(2048, 2048),
                    flip=False,
                    transforms=[
                        dict(type='Resize', keep_ratio=True),
                        dict(type='RandomFlip'),
                        dict(
                            type='Normalize',
                            mean=[123.675, 116.28, 103.53],
                            std=[58.395, 57.12, 57.375],
                            to_rgb=True),
                        dict(
                            type='Pad',
                            size_divisor=32,
                            pad_val=0,
                            seg_pad_val=255),
                        dict(type='ImageToTensor', keys=['img']),
                        dict(type='Collect', keys=['img'])
                    ])
            ]),
        dict(
            type='MaSTr1325Dataset',
            data_root=None,
            img_dir=
            '/root/autodl-tmp/SegMAN/segmentation/data/MaSTr1325_Fog/images',
            ann_dir='/root/autodl-tmp/SegMAN/segmentation/data/MaSTr1325/masks',
            split=
            '/root/autodl-tmp/SegMAN/segmentation/data/MaSTr1325_Fog/val_images_fog.txt',
            pipeline=[
                dict(type='LoadImageFromFile'),
                dict(
                    type='MultiScaleFlipAug',
                    img_scale=(2048, 2048),
                    flip=False,
                    transforms=[
                        dict(type='Resize', keep_ratio=True),
                        dict(type='RandomFlip'),
                        dict(
                            type='Normalize',
                            mean=[123.675, 116.28, 103.53],
                            std=[58.395, 57.12, 57.375],
                            to_rgb=True),
                        dict(
                            type='Pad',
                            size_divisor=32,
                            pad_val=0,
                            seg_pad_val=255),
                        dict(type='ImageToTensor', keys=['img']),
                        dict(type='Collect', keys=['img'])
                    ])
            ])
    ],
    test=[
        dict(
            type='MaSTr1325Dataset',
            data_root=None,
            img_dir=
            '/root/autodl-tmp/SegMAN/segmentation/data/MaSTr1325/images',
            ann_dir='/root/autodl-tmp/SegMAN/segmentation/data/MaSTr1325/masks',
            split=
            '/root/autodl-tmp/SegMAN/segmentation/data/MaSTr1325/val_images_clear.txt',
            pipeline=[
                dict(type='LoadImageFromFile'),
                dict(
                    type='MultiScaleFlipAug',
                    img_scale=(2048, 2048),
                    flip=False,
                    transforms=[
                        dict(type='Resize', keep_ratio=True),
                        dict(type='RandomFlip'),
                        dict(
                            type='Normalize',
                            mean=[123.675, 116.28, 103.53],
                            std=[58.395, 57.12, 57.375],
                            to_rgb=True),
                        dict(
                            type='Pad',
                            size_divisor=32,
                            pad_val=0,
                            seg_pad_val=255),
                        dict(type='ImageToTensor', keys=['img']),
                        dict(type='Collect', keys=['img'])
                    ])
            ]),
        dict(
            type='MaSTr1325Dataset',
            data_root=None,
            img_dir=
            '/root/autodl-tmp/SegMAN/segmentation/data/MaSTr1325_Fog/images',
            ann_dir='/root/autodl-tmp/SegMAN/segmentation/data/MaSTr1325/masks',
            split=
            '/root/autodl-tmp/SegMAN/segmentation/data/MaSTr1325_Fog/val_images_fog.txt',
            pipeline=[
                dict(type='LoadImageFromFile'),
                dict(
                    type='MultiScaleFlipAug',
                    img_scale=(2048, 2048),
                    flip=False,
                    transforms=[
                        dict(type='Resize', keep_ratio=True),
                        dict(type='RandomFlip'),
                        dict(
                            type='Normalize',
                            mean=[123.675, 116.28, 103.53],
                            std=[58.395, 57.12, 57.375],
                            to_rgb=True),
                        dict(
                            type='Pad',
                            size_divisor=32,
                            pad_val=0,
                            seg_pad_val=255),
                        dict(type='ImageToTensor', keys=['img']),
                        dict(type='Collect', keys=['img'])
                    ])
            ])
    ])
log_config = dict(
    interval=50, hooks=[dict(type='TextLoggerHook', by_epoch=False)])
dist_params = dict(backend='nccl')
log_level = 'INFO'
load_from = 'outputs/segman_mastr_mixed_final/best_weighted_final.pth'
resume_from = None
workflow = [('train', 1)]
cudnn_benchmark = True
optimizer = dict(
    type='AdamW',
    lr=1e-05,
    betas=(0.9, 0.999),
    weight_decay=0.01,
    paramwise_cfg=dict(
        custom_keys=dict(
            pos_block=dict(decay_mult=0.0),
            norm=dict(decay_mult=0.0),
            head=dict(lr_mult=10.0))))
optimizer_config = dict(
    type='GradientCumulativeOptimizerHook',
    cumulative_iters=2,
    grad_clip=dict(max_norm=5.0, norm_type=2))
lr_config = dict(
    policy='poly',
    warmup='linear',
    warmup_iters=1500,
    warmup_ratio=1e-06,
    power=1.0,
    min_lr=0.0,
    by_epoch=False)
runner = dict(type='IterBasedRunner', max_iters=10000)
checkpoint_config = dict(by_epoch=False, interval=2000, max_keep_ckpts=-1)
evaluation = dict(interval=170000, metric='mIoU')
clear_root = '/root/autodl-tmp/SegMAN/segmentation/data/MaSTr1325'
fog_root = '/root/autodl-tmp/SegMAN/segmentation/data/MaSTr1325_Fog'
train_clear_split = '/root/autodl-tmp/SegMAN/segmentation/data/MaSTr1325/train_images_clear.txt'
val_clear_split = '/root/autodl-tmp/SegMAN/segmentation/data/MaSTr1325/val_images_clear.txt'
train_fog_split = '/root/autodl-tmp/SegMAN/segmentation/data/MaSTr1325_Fog/train_images_fog.txt'
val_fog_split = '/root/autodl-tmp/SegMAN/segmentation/data/MaSTr1325_Fog/val_images_fog.txt'
ds_train_clear = dict(
    type='MaSTr1325Dataset',
    data_root=None,
    img_dir='/root/autodl-tmp/SegMAN/segmentation/data/MaSTr1325/images',
    ann_dir='/root/autodl-tmp/SegMAN/segmentation/data/MaSTr1325/masks',
    split=
    '/root/autodl-tmp/SegMAN/segmentation/data/MaSTr1325/train_images_clear.txt',
    pipeline=[
        dict(type='LoadImageFromFile'),
        dict(type='LoadAnnotations'),
        dict(type='Resize', img_scale=(1325, 954), ratio_range=(0.5, 2.0)),
        dict(type='RandomCrop', crop_size=(512, 512), cat_max_ratio=0.75),
        dict(type='RandomFlip', prob=0.5),
        dict(
            type='PhotoMetricDistortion',
            brightness_delta=32,
            contrast_range=(0.5, 1.5),
            saturation_range=(0.0, 2.0),
            hue_delta=18),
        dict(
            type='Normalize',
            mean=[123.675, 116.28, 103.53],
            std=[58.395, 57.12, 57.375],
            to_rgb=True),
        dict(type='Pad', size=(512, 512), pad_val=0, seg_pad_val=255),
        dict(type='DefaultFormatBundle'),
        dict(type='Collect', keys=['img', 'gt_semantic_seg'])
    ])
ds_train_fog = dict(
    type='MaSTr1325Dataset',
    data_root=None,
    img_dir='/root/autodl-tmp/SegMAN/segmentation/data/MaSTr1325_Fog/images',
    ann_dir='/root/autodl-tmp/SegMAN/segmentation/data/MaSTr1325/masks',
    split=
    '/root/autodl-tmp/SegMAN/segmentation/data/MaSTr1325_Fog/train_images_fog.txt',
    pipeline=[
        dict(type='LoadImageFromFile'),
        dict(type='LoadAnnotations'),
        dict(type='Resize', img_scale=(1325, 954), ratio_range=(0.5, 2.0)),
        dict(type='RandomCrop', crop_size=(512, 512), cat_max_ratio=0.75),
        dict(type='RandomFlip', prob=0.5),
        dict(
            type='PhotoMetricDistortion',
            brightness_delta=32,
            contrast_range=(0.5, 1.5),
            saturation_range=(0.0, 2.0),
            hue_delta=18),
        dict(
            type='Normalize',
            mean=[123.675, 116.28, 103.53],
            std=[58.395, 57.12, 57.375],
            to_rgb=True),
        dict(type='Pad', size=(512, 512), pad_val=0, seg_pad_val=255),
        dict(type='DefaultFormatBundle'),
        dict(type='Collect', keys=['img', 'gt_semantic_seg'])
    ])
ds_val_clear = dict(
    type='MaSTr1325Dataset',
    data_root=None,
    img_dir='/root/autodl-tmp/SegMAN/segmentation/data/MaSTr1325/images',
    ann_dir='/root/autodl-tmp/SegMAN/segmentation/data/MaSTr1325/masks',
    split=
    '/root/autodl-tmp/SegMAN/segmentation/data/MaSTr1325/val_images_clear.txt',
    pipeline=[
        dict(type='LoadImageFromFile'),
        dict(
            type='MultiScaleFlipAug',
            img_scale=(2048, 2048),
            flip=False,
            transforms=[
                dict(type='Resize', keep_ratio=True),
                dict(type='RandomFlip'),
                dict(
                    type='Normalize',
                    mean=[123.675, 116.28, 103.53],
                    std=[58.395, 57.12, 57.375],
                    to_rgb=True),
                dict(type='Pad', size_divisor=32, pad_val=0, seg_pad_val=255),
                dict(type='ImageToTensor', keys=['img']),
                dict(type='Collect', keys=['img'])
            ])
    ])
ds_val_fog = dict(
    type='MaSTr1325Dataset',
    data_root=None,
    img_dir='/root/autodl-tmp/SegMAN/segmentation/data/MaSTr1325_Fog/images',
    ann_dir='/root/autodl-tmp/SegMAN/segmentation/data/MaSTr1325/masks',
    split=
    '/root/autodl-tmp/SegMAN/segmentation/data/MaSTr1325_Fog/val_images_fog.txt',
    pipeline=[
        dict(type='LoadImageFromFile'),
        dict(
            type='MultiScaleFlipAug',
            img_scale=(2048, 2048),
            flip=False,
            transforms=[
                dict(type='Resize', keep_ratio=True),
                dict(type='RandomFlip'),
                dict(
                    type='Normalize',
                    mean=[123.675, 116.28, 103.53],
                    std=[58.395, 57.12, 57.375],
                    to_rgb=True),
                dict(type='Pad', size_divisor=32, pad_val=0, seg_pad_val=255),
                dict(type='ImageToTensor', keys=['img']),
                dict(type='Collect', keys=['img'])
            ])
    ])
find_unused_parameters = False
work_dir = 'outputs/segman_mastr_universal_robust'
gpu_ids = [0]
auto_resume = False
