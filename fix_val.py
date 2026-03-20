import os
import mmcv

# 找到 MMCV 分布式验证的底层路径
file_path = os.path.join(os.path.dirname(mmcv.__file__), 'parallel', 'distributed.py')
print(f"正在准备修复文件: {file_path}...")

with open(file_path, 'r', encoding='utf-8') as f:
    content = f.read()

# 替换引发崩溃的旧代码
old_str = "self._use_replicated_tensor_module"
new_str = "getattr(self, '_use_replicated_tensor_module', False)"

if old_str in content and new_str not in content:
    content = content.replace(old_str, new_str)
    with open(file_path, 'w', encoding='utf-8') as f:
        f.write(content)
    print("✅ 完美！MMCV 验证阶段 Bug 修复成功！")
else:
    print("⚠️ 代码可能已经修复过了。")
