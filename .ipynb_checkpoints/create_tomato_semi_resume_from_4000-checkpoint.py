import os
import mmcv
from mmcv import ConfigDict

# =========================================================
# 1. 读取官方半监督模板
# =========================================================
base_cfg = 'configs/detr_ssod/detr_ssod_dino_detr_r50_coco_120k.py'
cfg = mmcv.Config.fromfile(base_cfg)

classes = (
    'Bacterial_spot',
    'Early_blight',
    'Late_blight',
    'Leaf_Mold',
    'Septoria_leaf_spot'
)
num_classes = len(classes)

# =========================================================
# 2. 工具函数
# =========================================================
def ensure_cfgdict(x, key):
    if not hasattr(x, key) or getattr(x, key) is None:
        setattr(x, key, ConfigDict())
    return getattr(x, key)

def fix_data_cfg(data_cfg, split_type):
    target = data_cfg['dataset'] if 'dataset' in data_cfg else data_cfg
    target['classes'] = classes

    if split_type == 'sup':
        target['ann_file'] = '/root/autodl-tmp/coco_format/annotations/instances_train2017.json'
        target['img_prefix'] = '/root/autodl-tmp/coco_format/train2017/'
    elif split_type == 'unsup':
        target['ann_file'] = '/root/autodl-tmp/coco_format/annotations/instances_unlabeled2017.json'
        target['img_prefix'] = '/root/autodl-tmp/coco_format/unlabeled2017/'
    elif split_type == 'val':
        target['ann_file'] = '/root/autodl-tmp/coco_format/annotations/instances_val2017.json'
        target['img_prefix'] = '/root/autodl-tmp/coco_format/val2017/'

# =========================================================
# 3. 改类别数
# =========================================================
if hasattr(cfg.model, 'model') and hasattr(cfg.model.model, 'bbox_head'):
    cfg.model.model.bbox_head.num_classes = num_classes
elif hasattr(cfg.model, 'bbox_head'):
    cfg.model.bbox_head.num_classes = num_classes

# =========================================================
# 4. 改数据集
# =========================================================
fix_data_cfg(cfg.data.train.sup, 'sup')
fix_data_cfg(cfg.data.train.unsup, 'unsup')
fix_data_cfg(cfg.data.val, 'val')
fix_data_cfg(cfg.data.test, 'val')

# =========================================================
# 5. 基础设置
# =========================================================
cfg.cudnn_benchmark = True
cfg.data.workers_per_gpu = 8

# 关键：这次不是 load_from，而是 resume_from
cfg.load_from = None
cfg.resume_from = '/root/autodl-tmp/work_dirs/tomato_dino_semi_resume_from_4000/iter_7000.pth'

# 建议新开一个 work_dir，避免和崩掉那次日志混在一起
cfg.work_dir = '/root/autodl-tmp/work_dirs/tomato_dino_semi_resume_from_4000'
os.makedirs(cfg.work_dir, exist_ok=True)

cfg.log_config = dict(
    interval=100,
    hooks=[dict(type='TextLoggerHook', by_epoch=False)]
)

cfg.evaluation = dict(
    type='SubModulesDistEvalHook',
    interval=500,
    metric='bbox',
    save_best='bbox_mAP',
    by_epoch=False,
    evaluated_modules=['teacher']
)

cfg.checkpoint_config = dict(
    interval=500,
    by_epoch=False,
    max_keep_ckpts=5,
    create_symlink=False
)

# =========================================================
# 6. 只修“层级 + warm-up”
# =========================================================
outer_train_cfg = ensure_cfgdict(cfg.model, 'train_cfg')

if hasattr(cfg.model, 'model'):
    inner_train_cfg = ensure_cfgdict(cfg.model.model, 'train_cfg')
else:
    inner_train_cfg = ensure_cfgdict(cfg.model, 'train_cfg')

# 保持你这版干净 baseline 的阈值
outer_train_cfg.pseudo_label_initial_score_thr = 0.4
outer_train_cfg.unsup_weight = 4.0
outer_train_cfg.warm_up_step = 20000

inner_train_cfg.pseudo_label_initial_score_thr = 0.4
inner_train_cfg.unsup_weight = 4.0
inner_train_cfg.warm_up_step = 20000
inner_train_cfg.use_dynamic_thr = False

if hasattr(cfg.model, 'test_cfg') and cfg.model.test_cfg is not None:
    cfg.model.test_cfg.warm_up_step = 20000
if hasattr(cfg.model, 'model') and hasattr(cfg.model.model, 'test_cfg') and cfg.model.model.test_cfg is not None:
    cfg.model.model.test_cfg.warm_up_step = 20000

# =========================================================
# 7. 延长总训练
# 从 4000 接着训，建议拉到 12000
# =========================================================
cfg.runner.max_iters = 10000
cfg.lr_config.step = [9000]

# =========================================================
# 8. 不改增强
# =========================================================

# =========================================================
# 9. 导出配置
# =========================================================
save_path = 'configs/dino_detr/tomato_dino_semi_resume_from_4000.py'
os.makedirs(os.path.dirname(save_path), exist_ok=True)
cfg.dump(save_path)

print('✅ 已生成配置:', save_path)
print('resume_from =', cfg.resume_from)
print('work_dir =', cfg.work_dir)
print('max_iters =', cfg.runner.max_iters)
print('lr_step =', cfg.lr_config.step)

print('\n[Outer wrapper train_cfg]')
print('pseudo_label_initial_score_thr =', cfg.model.train_cfg.pseudo_label_initial_score_thr)
print('unsup_weight =', cfg.model.train_cfg.unsup_weight)
print('warm_up_step =', cfg.model.train_cfg.warm_up_step)

if hasattr(cfg.model, 'model'):
    print('\n[Inner detector train_cfg]')
    print('pseudo_label_initial_score_thr =', cfg.model.model.train_cfg.pseudo_label_initial_score_thr)
    print('unsup_weight =', cfg.model.model.train_cfg.unsup_weight)
    print('warm_up_step =', cfg.model.model.train_cfg.warm_up_step)
    print('use_dynamic_thr =', getattr(cfg.model.model.train_cfg, 'use_dynamic_thr', None))