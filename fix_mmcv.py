import os
import mmcv

# 找到 MMCV 安装的底层路径
file_path = os.path.join(os.path.dirname(mmcv.__file__), 'parallel', '_functions.py')
print(f"正在准备修复文件: {file_path}...")

with open(file_path, 'r', encoding='utf-8') as f:
    content = f.read()

# 替换引发崩溃的旧代码
old_str = "streams = [_get_stream(device) for device in target_gpus]"
import_str = "import torch\n"
new_str = "streams = [_get_stream(device if isinstance(device, torch.device) else torch.device('cuda', device)) for device in target_gpus]"

if old_str in content:
    # 确保有 torch 导入
    if 'import torch' not in content:
        content = import_str + content
    content = content.replace(old_str, new_str)
    with open(file_path, 'w', encoding='utf-8') as f:
        f.write(content)
    print("✅ 完美！MMCV 底层 Bug 修复成功！")
else:
    print("⚠️ 没找到旧代码，可能已经修复过了。")
