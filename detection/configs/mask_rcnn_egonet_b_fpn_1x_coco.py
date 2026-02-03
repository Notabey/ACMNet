_base_ = [
    './_base_/models/mask_rcnn_acmnet_fpn.py',
    './_base_/datasets/coco_instance.py',
    './_base_/schedules/schedule_1x.py',
    './_base_/default_runtime.py'
]

model = dict(
    pretrained=None,
    backbone=dict(        
        type='acmnet_b',
        pretrained="pretrain/acmnet_b.pth",
        frozen_stages=-1,
        num_classes=80,
        ),
    neck=dict(
        type='ACMNetFPN',
        in_channels=[256, 352, 448],
        out_channels=256,
        start_level=0,
        num_outs=5,
        num_extra_trans_convs=1,
        ))

data = dict(
    samples_per_gpu=4,
    workers_per_gpu=4,
)

# optimizer
optimizer = dict(_delete_=True, type='AdamW', lr=0.0001, betas=(0.9, 0.999), weight_decay=0.05,)
# optimizer_config = dict(grad_clip=None)
# do not use mmdet version fp16
# fp16 = None
optimizer_config = dict(grad_clip=None)
# learning policy
lr_config = dict(
    policy='step',
    warmup='linear',
    warmup_iters=500,
    warmup_ratio=0.001,
    step=[8, 11])
total_epochs = 12
