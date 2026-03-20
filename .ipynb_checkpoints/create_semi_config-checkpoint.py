import os
import mmcv

# 1. 载入官方的半监督模板
cfg = mmcv.Config.fromfile('configs/detr_ssod/detr_ssod_dino_detr_r50_coco_120k.py')

classes = ('Bacterial_spot', 'Early_blight', 'Late_blight', 'Leaf_Mold', 'Septoria_leaf_spot')

if 'model' in cfg.model:
    cfg.model.model.bbox_head.num_classes = 5
else:
    cfg.model.bbox_head.num_classes = 5


def fix_data_cfg(data_cfg, split_type):
    target = data_cfg['dataset'] if 'dataset' in data_cfg else data_cfg
    target['classes'] = classes

    if split_type == 'unsup':
        target['ann_file'] = '/root/autodl-tmp/coco_format/annotations/instances_unlabeled2017.json'
        target['img_prefix'] = '/root/autodl-tmp/coco_format/unlabeled2017/'
    elif split_type == 'sup':
        target['ann_file'] = '/root/autodl-tmp/coco_format/annotations/instances_train2017.json'
        target['img_prefix'] = '/root/autodl-tmp/coco_format/train2017/'
    elif split_type == 'val':
        target['ann_file'] = '/root/autodl-tmp/coco_format/annotations/instances_val2017.json'
        target['img_prefix'] = '/root/autodl-tmp/coco_format/val2017/'


fix_data_cfg(cfg.data.train.sup, 'sup')
fix_data_cfg(cfg.data.train.unsup, 'unsup')
fix_data_cfg(cfg.data.val, 'val')
fix_data_cfg(cfg.data.test, 'val')

# =================================================================
# 🚀 极致硬件加速 (利用 vGPU-32GB)
# =================================================================
cfg.cudnn_benchmark = True
if 'data' in cfg:
    cfg.data.workers_per_gpu = 8

# =================================================================
# 🚀 纯净实验设定：全新目录
# =================================================================
cfg.load_from = '/root/autodl-tmp/work_dirs/tomato_dino_baseline/epoch_48.pth'
cfg.work_dir = '/root/autodl-tmp/work_dirs/tomato_dino_semi_baseline_clean'

# =================================================================
# 🚀 极致日志精简与 mAP50 核心指标追踪
# =================================================================
# 🌟 闭嘴模式：平时不说话，每 500 轮伴随验证一起打印一次 Loss
cfg.log_config = dict(
    interval=100,
    hooks=[dict(type='TextLoggerHook', by_epoch=False)]
)

# 🌟 核心指标锁定：明确告诉框架，只死盯 mAP50 这个分数！
cfg.evaluation = dict(
    type='SubModulesDistEvalHook',
    interval=500,
    metric='bbox',
    save_best='bbox_mAP_50',  # 👈 锁定 mAP50 为唯一最高分标准
    by_epoch=False,
    evaluated_modules=['teacher']  # 👈 只测 Teacher，砍掉一半验证时间
)

# 🌟 权重保存策略：保留最近跑完的 3 个轮次兜底
cfg.checkpoint_config = dict(
    interval=500,
    by_epoch=False,
    max_keep_ckpts=3,  # 👈 存活最新的 3 个权重
    create_symlink=False
)

# =================================================================
# 🚀 完美复刻 64.4% 的收敛策略
# =================================================================
cfg.runner.max_iters = 10000
cfg.lr_config.step = [7000, 9000]

# =================================================================
# 🛑 还原原版 Semi-DETR (彻底移除 CADP)
# =================================================================
if getattr(cfg.model, 'train_cfg', None) is None:
    cfg.model.train_cfg = dict()

cfg.model.train_cfg.pseudo_label_initial_score_thr = 0.5
cfg.model.train_cfg.unsup_weight = 4.0

cfg.dump('configs/dino_detr/tomato_dino_semi_baseline_clean.py')
print("✅ 纯净极速版基线配置生成成功！已锁定 mAP50 指标，开启静音级日志！")