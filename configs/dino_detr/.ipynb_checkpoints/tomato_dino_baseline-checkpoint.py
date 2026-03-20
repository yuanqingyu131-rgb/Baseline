_base_ = [
    './dino_detr_r50_8x2_12e_coco.py'
]

# 1. 覆盖模型类别数 (踢出 Healthy 后，你只有 5 个病害检测类)
model = dict(
    bbox_head=dict(num_classes=5)
)

# 2. 定义你的类别名和数据路径
classes = ('Bacterial_spot', 'Early_blight', 'Late_blight', 'Leaf_Mold', 'Septoria_leaf_spot')
data_root = '/root/autodl-tmp/coco_format/'

# 3. 覆盖数据集配置
data = dict(
    samples_per_gpu=4, # Batch Size。如果你租的是 3090/4090 显卡，可以改成 8 以加速训练
    workers_per_gpu=4,
    train=dict(
        classes=classes,
        ann_file=data_root + 'annotations/instances_train2017.json',
        img_prefix=data_root + 'train2017/'
    ),
    val=dict(
        classes=classes,
        ann_file=data_root + 'annotations/instances_val2017.json',
        img_prefix=data_root + 'val2017/'
    ),
    test=dict(
        classes=classes,
        ann_file=data_root + 'annotations/instances_val2017.json',
        img_prefix=data_root + 'val2017/'
    )
)

# 4. 优化评价输出，每次验证时打印每个类别的具体 AP 得分
evaluation = dict(interval=1, metric='bbox', classwise=True)

# 覆盖默认的 12 轮训练，改为 50 轮，并在第 40 轮降低学习率
runner = dict(type='EpochBasedRunner', max_epochs=50)
lr_config = dict(step=[40])
