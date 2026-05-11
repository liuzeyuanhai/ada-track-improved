optimizer = dict(
    type='AdamW',
    lr=1e-4,  # 从5e-6提高到1e-4，因为bbox_loss过高需要更大的学习率来快速调整
    paramwise_cfg=dict(
        custom_keys={
            'img_backbone': dict(lr_mult=0.1),  # backbone使用较小的学习率
            'img_neck': dict(lr_mult=0.5),  # neck使用中等学习率
            'pts_bbox_head': dict(lr_mult=2.0),  # bbox head使用更大的学习率，重点学习位置回归
        }),
    weight_decay=0.01)
optimizer_config = dict(grad_clip=dict(max_norm=10, norm_type=2))  # 从5提高到10，允许更大的梯度更新
# learning policy
lr_config = dict(
    policy='CosineAnnealing',
    warmup='linear',
    warmup_iters=500,
    warmup_ratio=1.0 / 3,
    min_lr_ratio=1e-4)  # 从1e-3降低到1e-4，允许更小的最小学习率