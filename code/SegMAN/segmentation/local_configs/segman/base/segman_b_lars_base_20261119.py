_base_ = ['./segman_b_mastr.py']

custom_imports = dict(imports=[
    'mmseg.datasets.lars_views_20261119',
    'mmseg.models.segmentors.paired_maritime_20261118'], allow_failed_imports=False)
# The wrapper presents both RGB views to the standard SegMAN network for CE.
model = dict(type='PairedMaritime20261118', consistency_weight=0.,
             backbone=dict(pretrained='../pretrained/SegMAN_Encoder_b.pth.tar'),
             decode_head=dict(type='SegMANDecoder',loss_decode=dict(avg_non_ignore=True)))
load_from = None
resume_from = None
data_root = 'data/LaRS_20261119'
img_norm_cfg = dict(mean=[123.675,116.28,103.53], std=[58.395,57.12,57.375], to_rgb=True)
train_pipeline = [
    dict(type='LoadImageFromFile'), dict(type='LoadAnnotations', imdecode_backend='pillow'),
    dict(type='LaRSViews20261119', mean=img_norm_cfg['mean'], std=img_norm_cfg['std']),
    dict(type='DefaultFormatBundle'), dict(type='Collect', keys=['img','gt_semantic_seg'])]
test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='MultiScaleFlipAug', img_scale=[(512,384),(768,576)], flip=False, transforms=[
        dict(type='Resize',keep_ratio=True),dict(type='RandomFlip'),dict(type='Normalize',**img_norm_cfg),
        dict(type='Pad',size_divisor=32),dict(type='ImageToTensor',keys=['img']),
        dict(type='Collect',keys=['img'])])]
def split_cfg(split, pipeline):
    return dict(type='MaSTr1325Dataset',data_root=data_root,
                img_dir=split+'/images',ann_dir=split+'/semantic_masks',split=None,
                img_suffix='.jpg',seg_map_suffix='.png',pipeline=pipeline)
data = dict(_delete_=True,samples_per_gpu=2,workers_per_gpu=2,
            train=split_cfg('train',train_pipeline),val=split_cfg('val',test_pipeline),
            test=split_cfg('test',test_pipeline))
del split_cfg
optimizer = dict(_delete_=True,type='AdamW',lr=0.00006,weight_decay=0.01,
                 paramwise_cfg=dict(custom_keys={'backbone':dict(lr_mult=0.1)},norm_decay_mult=0.))
optimizer_config = dict(grad_clip=dict(max_norm=5.,norm_type=2))
runner = dict(type='IterBasedRunner',max_iters=16000)
lr_config = dict(warmup_iters=300)
evaluation = dict(_delete_=True,interval=1000,pre_eval=True,metric='mIoU',save_best='mIoU',rule='greater')
checkpoint_config = dict(by_epoch=False,interval=1000,max_keep_ckpts=2)
log_config = dict(interval=20)
work_dir = 'outputs/segman_b_lars_base_20261119'
